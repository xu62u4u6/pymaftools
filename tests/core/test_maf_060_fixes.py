"""Regression tests for 0.6.0 MAF correctness fixes."""

from __future__ import annotations

import pandas as pd
import pytest

from pymaftools.core.MAF import MAF, repeated_variants
from pymaftools.core.variant_groups import FUNCTIONAL_ORDER


def _make_maf(rows: list[dict], *, index: list[str] | None = None) -> MAF:
    base = {
        "Hugo_Symbol": "GENE1",
        "Chromosome": "chr1",
        "Start_Position": 100,
        "End_Position": 100,
        "Reference_Allele": "C",
        "Tumor_Seq_Allele1": "C",
        "Tumor_Seq_Allele2": "T",
        "Variant_Classification": "Missense_Mutation",
        "Variant_Type": "SNP",
        "sample_ID": "S1",
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    if index is not None:
        frame.index = pd.Index(index, name="mutation_id")
    return MAF(frame)


# --------------------------------------------------------------------------
# Bug 1: MAF.to_sigprofiler() column rename direction, filter & dedup
# --------------------------------------------------------------------------


def test_to_sigprofiler_renames_columns_filters_types_and_deduplicates(tmp_path):
    maf = _make_maf(
        [
            # Same variant annotated to two genes: Silent first, Nonsense second
            {
                "Hugo_Symbol": "GENE_A",
                "Chromosome": "chr1",
                "Start_Position": 100,
                "End_Position": 100,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": "Silent",
                "Variant_Type": "SNP",
                "sample_ID": "S1",
            },
            {
                "Hugo_Symbol": "GENE_B",
                "Chromosome": "chr1",
                "Start_Position": 100,
                "End_Position": 100,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": "Nonsense_Mutation",
                "Variant_Type": "SNP",
                "sample_ID": "S1",
            },
            # INS and DEL should be kept
            {
                "Hugo_Symbol": "GENE_C",
                "Chromosome": "chr2",
                "Start_Position": 200,
                "End_Position": 201,
                "Reference_Allele": "-",
                "Tumor_Seq_Allele2": "AG",
                "Variant_Classification": "Frame_Shift_Ins",
                "Variant_Type": "INS",
                "sample_ID": "S1",
            },
            {
                "Hugo_Symbol": "GENE_D",
                "Chromosome": "chr3",
                "Start_Position": 300,
                "End_Position": 302,
                "Reference_Allele": "ACG",
                "Tumor_Seq_Allele2": "-",
                "Variant_Classification": "Frame_Shift_Del",
                "Variant_Type": "DEL",
                "sample_ID": "S2",
            },
            # DNP and ONP should be filtered out
            {
                "Hugo_Symbol": "GENE_E",
                "Chromosome": "chr4",
                "Start_Position": 400,
                "End_Position": 401,
                "Reference_Allele": "CC",
                "Tumor_Seq_Allele2": "TT",
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "DNP",
                "sample_ID": "S2",
            },
            {
                "Hugo_Symbol": "GENE_F",
                "Chromosome": "chr5",
                "Start_Position": 500,
                "End_Position": 502,
                "Reference_Allele": "CCC",
                "Tumor_Seq_Allele2": "TTT",
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "ONP",
                "sample_ID": "S2",
            },
        ]
    )

    out_path = tmp_path / "sigprofiler.tsv"
    maf.to_sigprofiler(out_path)
    written = pd.read_csv(out_path, sep="\t")

    expected_cols = {
        "Sample",
        "chrom",
        "pos_start",
        "pos_end",
        "ref",
        "alt",
        "mut_type",
    }
    old_maf_cols = {
        "sample_ID",
        "Chromosome",
        "Start_Position",
        "End_Position",
        "Reference_Allele",
        "Tumor_Seq_Allele2",
        "Variant_Type",
    }
    assert expected_cols.issubset(written.columns)
    assert old_maf_cols.isdisjoint(written.columns)

    assert len(written) == 3
    assert set(written["mut_type"]) == {"SNP", "INS", "DEL"}
    snp_row = written[written["mut_type"] == "SNP"].iloc[0]
    assert snp_row["Sample"] == "S1"
    assert snp_row["chrom"] == "chr1"
    assert snp_row["pos_start"] == 100
    assert snp_row["pos_end"] == 100
    assert snp_row["ref"] == "C"
    assert snp_row["alt"] == "T"
    assert snp_row["Variant_Classification"] == "Nonsense_Mutation"
    assert snp_row["Hugo_Symbol"] == "GENE_B"


# --------------------------------------------------------------------------
# Bug 2: Non-GDC Variant_Classification aliases in severity ranking
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias_class", "other_class", "expected_group"),
    [
        ("Start_Codon_SNP", "Silent", "Truncating"),
        ("Start_Codon_SNP", "Missense_Mutation", "Truncating"),
        ("Start_Codon_SNP", "Splice_Region", "Truncating"),
        ("Stop_Codon_Ins", "Missense_Mutation", "Truncating"),
    ],
)
def test_non_gdc_alias_outranks_less_severe_class_regardless_of_order(
    alias_class, other_class, expected_group
):
    maf = _make_maf(
        [
            {"Hugo_Symbol": "GENE_A", "Variant_Classification": other_class},
            {"Hugo_Symbol": "GENE_B", "Variant_Classification": alias_class},
        ]
    )

    for ordered in (maf, MAF(maf.iloc[::-1].copy())):
        kept = ordered[~repeated_variants(ordered)]
        assert len(kept) == 1
        # Original non-GDC label is preserved without mutating the MAF.
        assert kept["Variant_Classification"].iloc[0] == alias_class
        counts = ordered.counts_by_functional_group
        assert list(counts.columns) == list(FUNCTIONAL_ORDER)
        assert counts.loc["S1", expected_group] == 1
        assert counts.loc["S1"].sum() == 1
        assert ordered.tmb_by_functional_group.loc["S1", f"tmb_{expected_group}"] == 1


# --------------------------------------------------------------------------
# Bug 3: Order-independent deduplication in MAF.to_mutation_table()
# --------------------------------------------------------------------------


def test_to_mutation_table_is_order_independent_for_duplicate_rows():
    rows = [
        {
            "Hugo_Symbol": "GENE_A",
            "Chromosome": "chr1",
            "Start_Position": 100,
            "End_Position": 100,
            "Reference_Allele": "C",
            "Tumor_Seq_Allele2": "T",
            "Variant_Classification": "Silent",
            "HGVSp_Short": "p.A10=",
            "sample_ID": "S1",
        },
        {
            "Hugo_Symbol": "GENE_B",
            "Chromosome": "chr1",
            "Start_Position": 100,
            "End_Position": 100,
            "Reference_Allele": "C",
            "Tumor_Seq_Allele2": "T",
            "Variant_Classification": "Start_Codon_SNP",
            "HGVSp_Short": "p.M1?",
            "sample_ID": "S1",
        },
        # Same mutation index across two samples with different severities
        {
            "Hugo_Symbol": "GENE_C",
            "Chromosome": "chr2",
            "Start_Position": 200,
            "End_Position": 200,
            "Reference_Allele": "G",
            "Tumor_Seq_Allele2": "A",
            "Variant_Classification": "Silent",
            "HGVSp_Short": "p.G20=",
            "sample_ID": "S1",
        },
        {
            "Hugo_Symbol": "GENE_C",
            "Chromosome": "chr2",
            "Start_Position": 200,
            "End_Position": 200,
            "Reference_Allele": "G",
            "Tumor_Seq_Allele2": "A",
            "Variant_Classification": "Missense_Mutation",
            "HGVSp_Short": "p.G20E",
            "sample_ID": "S2",
        },
    ]
    indices = ["mut1", "mut1", "mut2", "mut2"]

    forward = _make_maf(rows, index=indices)
    reversed_maf = _make_maf(list(reversed(rows)), index=list(reversed(indices)))

    table_fwd = forward.to_mutation_table()
    table_rev = reversed_maf.to_mutation_table()

    pd.testing.assert_frame_equal(pd.DataFrame(table_fwd), pd.DataFrame(table_rev))
    pd.testing.assert_frame_equal(
        table_fwd.feature_metadata, table_rev.feature_metadata
    )
    pd.testing.assert_frame_equal(
        table_fwd.sample_metadata.sort_index(), table_rev.sample_metadata.sort_index()
    )

    assert table_fwd.loc["mut1", "S1"] == "Start_Codon_SNP"
    assert table_fwd.feature_metadata.loc["mut1", "Variant_Classification"] == (
        "Start_Codon_SNP"
    )
    assert table_fwd.feature_metadata.loc["mut1", "Hugo_Symbol"] == "GENE_B"

    # Per-sample classes stay distinct while feature_metadata retains most damaging.
    assert table_fwd.loc["mut2", "S1"] == "Silent"
    assert table_fwd.loc["mut2", "S2"] == "Missense_Mutation"
    assert table_fwd.feature_metadata.loc["mut2", "Variant_Classification"] == (
        "Missense_Mutation"
    )


def test_to_mutation_table_handles_empty_maf():
    empty = MAF(
        pd.DataFrame(
            columns=[
                "Hugo_Symbol",
                "Chromosome",
                "Start_Position",
                "End_Position",
                "Reference_Allele",
                "Tumor_Seq_Allele2",
                "Variant_Classification",
                "sample_ID",
            ],
            index=pd.Index([], name="mutation_id"),
        )
    )
    table = empty.to_mutation_table()
    assert table.empty
    assert table.feature_metadata.empty
