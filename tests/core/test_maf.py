import gzip
import itertools

import pandas as pd
import pytest

from pymaftools.core.MAF import MAF
from pymaftools.core.PivotTable import PivotTable
from pymaftools.core.SampleManifest import SampleManifest
from pymaftools.core.variant_groups import FUNCTIONAL_ORDER


# Column header + a few data rows shared by every header-format variant below.
# Only the leading comment lines differ between files, so a correct reader must
# return identical content regardless of how many comment lines precede it.
_MAF_HEADER = "\t".join(
    [
        "Hugo_Symbol",
        "Chromosome",
        "Start_Position",
        "End_Position",
        "Reference_Allele",
        "Tumor_Seq_Allele1",
        "Tumor_Seq_Allele2",
        "Variant_Classification",
        "Variant_Type",
        "Protein_position",
    ]
)
_MAF_ROWS = [
    "TP53\tchr17\t7577120\t7577120\tC\tC\tT\tMissense_Mutation\tSNP\t273/393",
    "TP53\tchr17\t7578406\t7578406\tG\tG\tA\tNonsense_Mutation\tSNP\t196/393",
    "EGFR\tchr7\t55259515\t55259515\tT\tT\tG\tMissense_Mutation\tSNP\t858/1210",
    "KRAS\tchr12\t25398284\t25398284\tC\tC\tA\tMissense_Mutation\tSNP\t12/189",
]


def _write_maf(path, comment_lines):
    """Write the shared MAF body, prefixed with the given comment lines."""
    lines = list(comment_lines) + [_MAF_HEADER] + _MAF_ROWS
    path.write_text("\n".join(lines) + "\n")
    return path


# Header-format variants: (id, list of leading comment lines).
# "multi_comment" reproduces the exact failure Allison reported
# (ParserError: Expected 1 fields ..., saw N) on the old skiprows=1 reader.
_HEADER_FORMATS = [
    ("no_comment", []),
    ("one_comment", ["#version 2.4"]),
    (
        "multi_comment",
        ["#version 2.4", "#filedate 20240101", "#annotator vcf2maf"],
    ),
]


def _build_maf_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Hugo_Symbol": [
                "TP53",
                "TP53",
                "EGFR",
                "EGFR",
                "KRAS",
                "KRAS",
                "PIK3CA",
                "PIK3CA",
            ],
            "Start_Position": [100, 101, 200, 201, 300, 301, 400, 401],
            "End_Position": [100, 101, 200, 201, 300, 301, 400, 401],
            "Reference_Allele": ["C", "G", "A", "A", "G", "G", "T", "T"],
            "Tumor_Seq_Allele1": ["C", "G", "A", "A", "G", "G", "T", "T"],
            "Tumor_Seq_Allele2": ["T", "A", "T", "C", "A", "T", "C", "G"],
            "Variant_Classification": [
                "Missense_Mutation",
                "Nonsense_Mutation",
                "Frame_Shift_Del",
                "Splice_Site",
                "Silent",
                "Missense_Mutation",
                "Missense_Mutation",
                "Frame_Shift_Ins",
            ],
            "Variant_Type": ["SNP", "SNP", "DEL", "SNP", "SNP", "SNP", "INS", "SNP"],
            "Tumor_Sample_Barcode": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "sample_ID": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "Protein_position": [
                "100/400",
                "120/400",
                "50/300",
                "60/300",
                "70/250",
                "71/250",
                "30/150",
                "31/150",
            ],
        }
    ).reset_index(drop=True)


def test_to_pivot_table_returns_expected_axes_and_metadata():
    maf = MAF(_build_maf_df())

    table = maf.to_pivot_table()

    assert isinstance(table, PivotTable)
    assert set(table.index) == {"TP53", "EGFR", "KRAS", "PIK3CA"}
    assert set(table.columns) == {"s1", "s2", "s3", "s4"}
    assert "mutations_count" in table.sample_metadata.columns
    assert table.loc["TP53", "s1"] == "Multi_Hit"


def test_to_gene_table_matches_to_pivot_table_alias():
    """to_gene_table is canonical; to_pivot_table is a backward-compatible alias."""
    maf = MAF(_build_maf_df())

    from tests._helpers import assert_pivot_equal

    gene_table = maf.to_gene_table()
    aliased = maf.to_pivot_table()

    assert isinstance(gene_table, PivotTable)
    assert_pivot_equal(gene_table, aliased)


def test_to_gene_table_matches_explicit_mutation_level_collapse():
    maf = MAF(_build_maf_df())

    direct = maf.to_gene_table()
    explicit = maf.to_mutation_table().to_gene_level()

    pd.testing.assert_frame_equal(pd.DataFrame(direct), pd.DataFrame(explicit))
    pd.testing.assert_frame_equal(direct.sample_metadata, explicit.sample_metadata)
    pd.testing.assert_frame_equal(direct.feature_metadata, explicit.feature_metadata)


def test_read_csv_preserves_hugo_symbol_and_sets_sample_id(tmp_path):
    """Regression for read_csv treating Hugo_Symbol as a mutation index."""
    csv_path = tmp_path / "gene-indexed-maf.csv"
    source = _build_maf_df().rename(columns={"Tumor_Sample_Barcode": "Sample"})
    source = source.drop(columns="sample_ID")
    source.to_csv(csv_path, index=False)
    maf = MAF.read_csv(csv_path, sep=",", sample_col="Sample")
    maf = maf.filter_maf(MAF.nonsynonymous_types)

    table = maf.to_pivot_table()

    assert table.loc["TP53", "s1"] == "Multi_Hit"
    assert "Hugo_Symbol" in maf.columns
    pd.testing.assert_series_equal(maf["sample_ID"], maf["Sample"], check_names=False)


def test_read_csv_rejects_missing_sample_column(tmp_path):
    csv_path = tmp_path / "maf.csv"
    _build_maf_df().to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing requested sample column 'Missing'"):
        MAF.read_csv(csv_path, sep=",", sample_col="Missing")


def test_read_csv_preserves_serialized_mutation_index(tmp_path):
    maf = MAF(_build_maf_df()).change_index_level()
    csv_path = tmp_path / "serialized-maf.tsv"
    maf.to_csv(csv_path)

    restored = MAF.read_csv(csv_path)

    pd.testing.assert_index_equal(restored.index, maf.index)
    assert "Hugo_Symbol" in restored.columns


def test_to_pivot_table_accepts_hugo_symbol_named_index():
    maf = MAF(_build_maf_df().set_index("Hugo_Symbol"))
    maf = maf.filter_maf(MAF.nonsynonymous_types)

    table = maf.to_pivot_table()

    assert table.loc["TP53", "s1"] == "Multi_Hit"
    assert "Hugo_Symbol" not in maf.columns


def test_to_mutation_table_accepts_named_mutation_index():
    maf = MAF(_build_maf_df()).change_index_level()
    maf.index.name = "mutation_id"

    table = maf.to_mutation_table()

    assert table.index.name == "mutation_id"
    assert "Hugo_Symbol" in table.feature_metadata.columns


def test_to_maf_canonical_and_deprecated_aliases(tmp_path):
    """to_maf is canonical; to_MAF/write_maf warn but produce identical output."""
    maf = MAF(_build_maf_df())

    canonical = tmp_path / "canonical.maf"
    maf.to_maf(canonical)
    expected = canonical.read_text()

    legacy_camel = tmp_path / "camel.maf"
    with pytest.warns(DeprecationWarning, match="to_maf"):
        maf.to_MAF(legacy_camel)
    assert legacy_camel.read_text() == expected

    legacy_write = tmp_path / "write.maf"
    with pytest.warns(DeprecationWarning, match="to_maf"):
        maf.write_maf(legacy_write)
    assert legacy_write.read_text() == expected


def test_merge_mutations_covers_false_single_and_multi_hit():
    assert MAF.merge_mutations(pd.Series([False, False])) is False
    assert (
        MAF.merge_mutations(pd.Series(["Splice_Site", False], index=[0, 10]))
        == "Splice_Site"
    )
    assert (
        MAF.merge_mutations(pd.Series(["Missense_Mutation", "Nonsense_Mutation"]))
        == "Multi_Hit"
    )


def test_filter_maf_and_select_samples():
    maf = MAF(_build_maf_df())

    filtered = maf.filter_maf(MAF.nonsynonymous_types)
    selected = maf.select_samples(["s1", "s2"])

    assert set(filtered["Variant_Classification"]).issubset(
        set(MAF.nonsynonymous_types)
    )
    assert set(selected["sample_ID"]) == {"s1", "s2"}


def test_change_index_level_builds_composite_index():
    maf = MAF(_build_maf_df())

    reindexed = maf.change_index_level()

    expected = "TP53|100|100|C|C|T"
    assert expected in reindexed.index


def test_to_base_change_pivot_table_computes_ti_tv():
    base_change_df = pd.DataFrame(
        {
            "Hugo_Symbol": [f"G{i}" for i in range(12)],
            "Start_Position": list(range(1, 13)),
            "End_Position": list(range(1, 13)),
            "Reference_Allele": [
                "A",
                "C",
                "G",
                "T",
                "A",
                "A",
                "C",
                "C",
                "G",
                "G",
                "T",
                "T",
            ],
            "Tumor_Seq_Allele1": ["A"] * 12,
            "Tumor_Seq_Allele2": [
                "G",
                "T",
                "A",
                "C",
                "C",
                "T",
                "A",
                "G",
                "C",
                "T",
                "A",
                "G",
            ],
            "Variant_Classification": ["Missense_Mutation"] * 12,
            "Variant_Type": ["SNP"] * 12,
            "Tumor_Sample_Barcode": ["s1"] * 12,
            "sample_ID": ["s1"] * 12,
            "Protein_position": ["1/100"] * 12,
        }
    ).reset_index(drop=True)
    maf = MAF(base_change_df)

    base_change = maf.to_base_change_pivot_table()

    assert isinstance(base_change, PivotTable)
    assert base_change.sample_metadata.loc["s1", "ti"] == 4
    assert base_change.sample_metadata.loc["s1", "tv"] == 8
    assert base_change.sample_metadata.loc["s1", "ti/tv"] == pytest.approx(0.5)


def test_sort_by_chrom_uses_natural_genomic_order():
    maf = MAF(
        pd.DataFrame(
            {
                "Chromosome": ["chr10", "chr2", "X", "chr1", "chrM", "Y", "MT"],
                "Start_Position": [1, 2, 1, 5, 3, 1, 4],
                "End_Position": [1, 2, 1, 5, 3, 1, 4],
            }
        )
    )

    sorted_maf = maf.sort_by_chrom()

    assert sorted_maf["Chromosome"].tolist() == [
        "chr1",
        "chr2",
        "chr10",
        "X",
        "Y",
        "chrM",
        "MT",
    ]


@pytest.mark.parametrize("variant_type", ["SNP", "DEL"])
def test_base_change_table_is_complete_and_handles_zero_transversions(variant_type):
    maf = MAF(
        pd.DataFrame(
            {
                "Reference_Allele": ["A"],
                "Tumor_Seq_Allele2": ["G"],
                "Variant_Type": [variant_type],
                "sample_ID": ["s1"],
            }
        )
    )

    base_change = maf.to_base_change_pivot_table()

    assert base_change.shape == (12, 1)
    assert base_change.loc["A→G", "s1"] == (1 if variant_type == "SNP" else 0)
    assert base_change.loc["T→C", "s1"] == 0
    assert base_change.sample_metadata.loc["s1", "tv"] == 0
    assert pd.isna(base_change.sample_metadata.loc["s1", "ti/tv"])


def test_gene_level_annotations_accept_string_gene_pheno_and_match_paths():
    maf = MAF(_build_maf_df().iloc[:2].copy())
    maf["GENE_PHENO"] = ["0", "1"]
    maf["hotspot"] = ["N", "Y"]
    maf["COSMIC"] = [pd.NA, "COSM1"]

    direct = maf.to_gene_table()
    collapsed = maf.to_mutation_table().to_gene_level()

    for table in (direct, collapsed):
        assert bool(table.feature_metadata.loc["TP53", "GENE_PHENO"])
        assert bool(table.feature_metadata.loc["TP53", "hotspot"])
        assert bool(table.feature_metadata.loc["TP53", "COSMIC"])


def test_read_csv_reindex_and_sigprofiler_export(tmp_path):
    maf_df = _build_maf_df()
    csv_path = tmp_path / "maf.tsv"
    maf_df.to_csv(csv_path, sep="\t", index=False)

    maf = MAF.read_csv(csv_path, reindex=True)
    out_path = tmp_path / "sigprofiler.tsv"
    maf.to_sigprofiler(out_path)
    written = pd.read_csv(out_path, sep="\t")

    assert {
        "Sample",
        "pos_start",
        "pos_end",
        "ref",
        "alt",
        "mut_type",
    }.issubset(written.columns)
    assert "sample_ID" not in written.columns
    assert "Variant_Type" not in written.columns
    assert set(written["mut_type"].unique()).issubset({"SNP", "INS", "DEL"})


def test_get_protein_info_returns_mutation_summary():
    maf = MAF(_build_maf_df())

    aa_length, mutations = maf.get_protein_info("TP53")

    assert aa_length == 400
    assert isinstance(mutations, list)
    assert all({"position", "type", "count"}.issubset(m.keys()) for m in mutations)


@pytest.mark.parametrize(
    "fmt_id, comment_lines", _HEADER_FORMATS, ids=[f[0] for f in _HEADER_FORMATS]
)
def test_read_maf_handles_varying_comment_lines(tmp_path, fmt_id, comment_lines):
    """read_maf must parse files with 0, 1, or many leading comment lines."""
    maf_path = _write_maf(tmp_path / f"{fmt_id}.maf", comment_lines)

    maf = MAF.read_maf(maf_path, sample_ID="s1")

    # All required columns present and correctly aligned (no header drift).
    assert set(MAF.index_col).issubset(maf.columns)
    assert "Variant_Classification" in maf.columns
    # 4 data rows, every row tagged with the requested sample_ID.
    assert len(maf) == 4
    assert (maf["sample_ID"] == "s1").all()
    # Composite index built from index_col.
    assert "TP53|7577120|7577120|C|C|T" in maf.index


def test_read_maf_is_identical_across_header_formats(tmp_path):
    """Same body + different comment headers => identical parsed MAF."""
    frames = []
    for fmt_id, comment_lines in _HEADER_FORMATS:
        path = _write_maf(tmp_path / f"{fmt_id}.maf", comment_lines)
        maf = MAF.read_maf(path, sample_ID="s1")
        frames.append(pd.DataFrame(maf).reset_index(drop=True))

    for other in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], other)


def test_read_maf_supports_gzip_with_leading_comments(tmp_path):
    path = tmp_path / "mutations.maf.gz"
    lines = ["#version 2.4", "#filedate 20240101", _MAF_HEADER] + _MAF_ROWS
    with gzip.open(path, mode="wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    maf = MAF.read_maf(path, sample_ID="sample-gz")

    assert MAF._count_leading_comment_lines(path) == 2
    assert len(maf) == 4
    assert (maf["sample_ID"] == "sample-gz").all()
    assert "TP53|7577120|7577120|C|C|T" in maf.index


def test_read_maf_auto_detects_comma_separated_input(tmp_path):
    path = tmp_path / "mutations.csv"
    pd.DataFrame(
        {
            "Hugo_Symbol": ["TP53"],
            "Start_Position": [100],
            "End_Position": [100],
            "Reference_Allele": ["C"],
            "Tumor_Seq_Allele1": ["C"],
            "Tumor_Seq_Allele2": ["T"],
            "Tumor_Sample_Barcode": ["sample-1"],
        }
    ).to_csv(path, index=False)

    maf = MAF.read_maf(path)

    assert list(maf["Hugo_Symbol"]) == ["TP53"]
    assert list(maf["sample_ID"]) == ["sample-1"]


def test_read_maf_reports_actionable_delimiter_mismatch(tmp_path):
    path = tmp_path / "mutations.csv"
    pd.DataFrame(
        {
            "Hugo_Symbol": ["TP53"],
            "Start_Position": [100],
            "End_Position": [100],
            "Reference_Allele": ["C"],
            "Tumor_Seq_Allele1": ["C"],
            "Tumor_Seq_Allele2": ["T"],
            "Tumor_Sample_Barcode": ["sample-1"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Delimiter mismatch"):
        MAF.read_maf(path, sep="\t")


def test_read_maf_to_pivot_table_and_tmb_end_to_end(tmp_path):
    """Full flow: read two single-sample MAFs -> merge -> pivot -> TMB."""
    path_a = _write_maf(tmp_path / "a.maf", ["#version 2.4"])
    path_b = _write_maf(
        tmp_path / "b.maf",
        ["#version 2.4", "#filedate 20240101"],
    )

    maf = MAF.merge_mafs(
        [
            MAF.read_maf(path_a, sample_ID="sample_A"),
            MAF.read_maf(path_b, sample_ID="sample_B"),
        ]
    )
    pivot = maf.to_pivot_table()

    # to_pivot_table provides mutations_count but NOT TMB.
    assert "mutations_count" in pivot.sample_metadata.columns
    assert "TMB" not in pivot.sample_metadata.columns

    # calculate_tmb returns a NEW table; the original is left untouched.
    with_tmb = pivot.calculate_tmb(default_capture_size=40)
    assert "TMB" not in pivot.sample_metadata.columns
    assert "TMB" in with_tmb.sample_metadata.columns

    expected = with_tmb.sample_metadata["mutations_count"] / 40
    pd.testing.assert_series_equal(
        with_tmb.sample_metadata["TMB"], expected, check_names=False
    )


# --- sample_ID resolution ---------------------------------------------------
# A standard multi-sample MAF carries per-row sample identity in
# Tumor_Sample_Barcode. read_maf must preserve those samples by default,
# instead of collapsing the whole file into one sample.
_MULTI_SAMPLE_HEADER = "\t".join(
    [
        "Hugo_Symbol",
        "Start_Position",
        "End_Position",
        "Reference_Allele",
        "Tumor_Seq_Allele1",
        "Tumor_Seq_Allele2",
        "Variant_Classification",
        "Tumor_Sample_Barcode",
    ]
)
_MULTI_SAMPLE_ROWS = [
    "TP53\t1\t1\tC\tC\tT\tMissense_Mutation\tpatient_1",
    "EGFR\t2\t2\tA\tA\tG\tMissense_Mutation\tpatient_1",
    "KRAS\t3\t3\tG\tG\tA\tMissense_Mutation\tpatient_2",
]


def _write_multi_sample_maf(path):
    path.write_text(
        "#version 2.4\n"
        + _MULTI_SAMPLE_HEADER
        + "\n"
        + "\n".join(_MULTI_SAMPLE_ROWS)
        + "\n"
    )
    return path


def test_read_maf_defaults_sample_id_to_tumor_sample_barcode(tmp_path):
    """Without sample_ID, per-row Tumor_Sample_Barcode keeps samples distinct."""
    maf_path = _write_multi_sample_maf(tmp_path / "cohort.maf")

    maf = MAF.read_maf(maf_path)

    assert list(maf["sample_ID"]) == ["patient_1", "patient_1", "patient_2"]
    # The whole point: a multi-sample MAF yields multiple pivot columns.
    pivot = maf.to_pivot_table()
    assert set(pivot.columns) == {"patient_1", "patient_2"}


def test_read_maf_explicit_sample_id_overrides_barcode(tmp_path):
    """Explicit sample_ID still collapses the file to one sample (back-compat)."""
    maf_path = _write_multi_sample_maf(tmp_path / "cohort.maf")

    maf = MAF.read_maf(maf_path, sample_ID="s1")

    assert (maf["sample_ID"] == "s1").all()


def test_read_maf_prefix_suffix_applied_per_row(tmp_path):
    maf_path = _write_multi_sample_maf(tmp_path / "cohort.maf")

    maf = MAF.read_maf(maf_path, preffix="C_", suffix="_T")

    assert list(maf["sample_ID"]) == ["C_patient_1_T", "C_patient_1_T", "C_patient_2_T"]


def test_read_maf_raises_when_no_sample_id_and_no_barcode(tmp_path):
    """Fail loud rather than silently mislabel when sample identity is unknown."""
    maf_path = _write_maf(tmp_path / "no_barcode.maf", ["#version 2.4"])

    with pytest.raises(ValueError, match="Tumor_Sample_Barcode"):
        MAF.read_maf(maf_path)


def test_read_maf_reports_missing_index_columns(tmp_path):
    path = tmp_path / "missing-column.maf"
    pd.DataFrame(
        {
            "Hugo_Symbol": ["TP53"],
            "Start_Position": [1],
            "Reference_Allele": ["A"],
            "Tumor_Seq_Allele1": ["A"],
            "Tumor_Seq_Allele2": ["T"],
            "Tumor_Sample_Barcode": ["sample-1"],
        }
    ).to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="End_Position"):
        MAF.read_maf(path)


def test_funcotator_normalization_and_filter_maf_alias_warning():
    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "KRAS", "EGFR", "TTN"],
            "Chromosome": ["chr17", "chr12", "chr7", "chr2"],
            "Start_Position": [10, 20, 30, 40],
            "End_Position": [10, 20, 31, 40],
            "Reference_Allele": ["C", "G", "AT", "G"],
            "Tumor_Seq_Allele1": ["C", "G", "AT", "G"],
            "Tumor_Seq_Allele2": ["T", "A", "-", "A"],
            "Variant_Classification": [
                "MISSENSE",
                "NONSENSE",
                "FRAME_SHIFT_DEL",
                "SILENT",
            ],
            "sample_ID": ["S1", "S1", "S1", "S1"],
        }
    )

    with pytest.warns(UserWarning, match="normalize_variant_classifications"):
        dropped = maf.filter_maf(MAF.nonsynonymous_types)
    assert len(dropped) == 0

    normalized = maf.normalize_variant_classifications()
    assert normalized["Variant_Classification"].tolist() == [
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Frame_Shift_Del",
        "Silent",
    ]
    kept = normalized.filter_maf(MAF.nonsynonymous_types)
    assert kept["Hugo_Symbol"].tolist() == ["TP53", "KRAS", "EGFR"]


def test_filter_events_and_tmb_audit_qc_thresholds():
    from pymaftools.core.SampleManifest import SampleManifest

    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "KRAS", "EGFR", "BRAF", "PIK3CA"],
            "Chromosome": ["chr17", "chr12", "chr7", "chr7", "chr3"],
            "Start_Position": [1, 2, 3, 4, 5],
            "End_Position": [1, 2, 3, 4, 5],
            "Reference_Allele": ["C", "G", "A", "T", "G"],
            "Tumor_Seq_Allele1": ["C", "G", "A", "T", "G"],
            "Tumor_Seq_Allele2": ["T", "A", "G", "A", "C"],
            "Variant_Classification": ["Missense_Mutation"] * 5,
            "FILTER": ["PASS"] * 5,
            "t_alt_count": [10, 2, 1, 15, 8],
            "t_depth": [100, 100, 10, 100, 40],
            "gnomAD_AF": [0.0, 0.0, 0.0, 0.02, float("nan")],
            "sample_ID": ["S1"] * 5,
        }
    )

    filtered = maf.filter_events(min_vaf=0.05, min_depth=20, max_gnomad_af=0.001)
    # TP53 (VAF=0.10, depth=100, gnomAD=0) and PIK3CA (VAF=0.20, depth=40, gnomAD=NaN) pass
    assert filtered["Hugo_Symbol"].tolist() == ["TP53", "PIK3CA"]

    manifest = SampleManifest(
        pd.DataFrame(
            {"patient_id": ["P1"], "eligible": [True], "callable_mb": [2.0]},
            index=pd.Index(["S1"], name="sample_ID"),
        )
    )
    audit = maf.calculate_tmb_audit(
        manifest,
        min_vaf=0.05,
        min_depth=20,
        max_gnomad_af=0.001,
    )
    assert audit.summary.loc["S1", "mutation_count"] == 2
    assert audit.summary.loc["S1", "TMB"] == pytest.approx(1.0)
    reasons = dict(
        zip(audit.events["Hugo_Symbol"], audit.events["exclusion_reason"])
    )
    assert pd.isna(reasons["TP53"])
    assert pd.isna(reasons["PIK3CA"])
    assert reasons["KRAS"] == "low_vaf"
    assert reasons["EGFR"] == "low_depth"
    assert reasons["BRAF"] == "population_af"
    assert audit.provenance.parameters["min_vaf"] == 0.05
    assert audit.provenance.parameters["min_depth"] == 20
    assert audit.provenance.parameters["max_gnomad_af"] == 0.001


def test_counts_by_functional_group_and_tmb_prefix_compat():
    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "KRAS", "EGFR", "TTN"],
            "Chromosome": ["chr17", "chr12", "chr7", "chr2"],
            "Start_Position": [1, 2, 3, 4],
            "End_Position": [1, 2, 3, 4],
            "Reference_Allele": ["C", "G", "A", "T"],
            "Tumor_Seq_Allele1": ["C", "G", "A", "T"],
            "Tumor_Seq_Allele2": ["T", "A", "G", "C"],
            "Variant_Classification": [
                "Missense_Mutation",
                "Nonsense_Mutation",
                "Silent",
                "Missense_Mutation",
            ],
            "sample_ID": ["S1", "S1", "S1", "S2"],
        }
    )

    counts = maf.counts_by_functional_group
    assert list(counts.columns) == list(FUNCTIONAL_ORDER)
    assert counts.loc["S1", "Missense"] == 1
    assert counts.loc["S1", "Truncating"] == 1
    assert counts.loc["S1", "Silent"] == 1
    assert counts.loc["S2", "Missense"] == 1
    assert counts.loc["S2", "Truncating"] == 0

    prefixed = maf.tmb_by_functional_group
    assert list(prefixed.columns) == [f"tmb_{col}" for col in FUNCTIONAL_ORDER]
    assert prefixed.loc["S1", "tmb_Missense"] == 1
    assert prefixed.loc["S1", "tmb_Truncating"] == 1


def test_de_novo_start_maps_to_five_prime_utr_not_coding():
    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "KRAS"],
            "Chromosome": ["chr17", "chr12"],
            "Start_Position": [10, 20],
            "End_Position": [10, 20],
            "Reference_Allele": ["C", "G"],
            "Tumor_Seq_Allele1": ["C", "G"],
            "Tumor_Seq_Allele2": ["T", "A"],
            "Variant_Classification": [
                "De_novo_Start_InFrame",
                "De_novo_Start_OutOfFrame",
            ],
            "sample_ID": ["S1", "S1"],
        }
    )
    normalized = maf.normalize_variant_classifications()
    assert normalized["Variant_Classification"].tolist() == ["5'UTR", "5'UTR"]
    assert len(normalized.filter_maf(MAF.nonsynonymous_types)) == 0
    assert normalized.counts_by_functional_group.loc["S1", "Truncating"] == 0


def test_filter_events_ignores_vep_population_af_when_tumor_counts_present():
    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "KRAS"],
            "Chromosome": ["chr17", "chr12"],
            "Start_Position": [1, 2],
            "End_Position": [1, 2],
            "Reference_Allele": ["C", "G"],
            "Tumor_Seq_Allele1": ["C", "G"],
            "Tumor_Seq_Allele2": ["T", "A"],
            "Variant_Classification": ["Missense_Mutation", "Missense_Mutation"],
            "AF": [float("nan"), float("nan")],  # VEP 1000G population AF
            "t_alt_count": [20, 1],
            "t_depth": [100, 100],
            "sample_ID": ["S1", "S1"],
        }
    )
    kept = maf.filter_events(min_vaf=0.05)
    assert kept["Hugo_Symbol"].tolist() == ["TP53"]


def test_sliced_maf_does_not_resurrect_dropped_manifest_samples():
    from pymaftools.core.SampleManifest import SampleManifest

    maf = MAF(
        {
            "Hugo_Symbol": ["TP53", "TP53", "KRAS"],
            "Chromosome": ["chr17", "chr17", "chr12"],
            "Start_Position": [1, 1, 2],
            "End_Position": [1, 1, 2],
            "Reference_Allele": ["C", "C", "G"],
            "Tumor_Seq_Allele1": ["C", "C", "G"],
            "Tumor_Seq_Allele2": ["T", "T", "A"],
            "Variant_Classification": ["Missense_Mutation"] * 3,
            "sample_ID": ["A", "C", "B"],
        }
    )
    maf.sample_manifest = SampleManifest(
        pd.DataFrame(
            {"patient_id": ["P1", "P2", "P3", "P4"], "eligible": [True] * 4},
            index=pd.Index(["A", "B", "C", "D"], name="sample_ID"),
        )
    )

    sub = maf[maf["sample_ID"].isin(["A", "B"])]
    with pytest.warns(UserWarning, match="sliced subsets never resurrect"):
        gene_table = sub.to_gene_table()
    assert list(gene_table.columns) == ["A", "B"]
    assert gene_table.calculate_feature_frequency()["TP53"] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# per-sample totals count a variant once (issue #91)
# --------------------------------------------------------------------------


def _event_rows(*rows: dict) -> MAF:
    """One event per dict; unspecified fields describe the same variant in S1."""
    base = {
        "Hugo_Symbol": "GENE1",
        "Chromosome": "chr1",
        "Start_Position": 100,
        "End_Position": 100,
        "Reference_Allele": "C",
        "Tumor_Seq_Allele1": "C",
        "Tumor_Seq_Allele2": "T",
        "Variant_Classification": "Missense_Mutation",
        "sample_ID": "S1",
    }
    return MAF(pd.DataFrame([{**base, **row} for row in rows]))


_TMB_COLUMNS = [f"tmb_{group}" for group in FUNCTIONAL_ORDER]


@pytest.mark.filterwarnings("ignore:.*non-nonsynonymous events")
def test_variant_on_two_genes_is_one_mutation_in_sample_totals():
    maf = _event_rows(
        {"Hugo_Symbol": "GENE1", "Variant_Classification": "Silent"},
        {"Hugo_Symbol": "GENE2", "Variant_Classification": "Nonsense_Mutation"},
        {"Hugo_Symbol": "GENE1", "Start_Position": 200},
        {"Hugo_Symbol": "GENE1", "sample_ID": "S2"},
    )

    for order in itertools.permutations(range(len(maf))):
        shuffled = MAF(maf.iloc[list(order)])
        assert shuffled.mutations_count.to_dict() == {"S1": 2, "S2": 1}
        groups = shuffled.counts_by_functional_group
        assert groups.loc["S1"].to_dict() == {
            **dict.fromkeys(FUNCTIONAL_ORDER, 0),
            "Truncating": 1,
            "Missense": 1,
        }

        table = shuffled.to_gene_table()
        assert table.loc["GENE2", "S1"] == "Nonsense_Mutation"
        assert table.loc["GENE1", "S1"] == "Multi_Hit"
        for derived in (
            table,
            shuffled.to_variant_class_counts(),
            shuffled.change_index_level().to_mutation_table(),
        ):
            metadata = derived.sample_metadata
            assert metadata["mutations_count"].to_dict() == {"S1": 2, "S2": 1}
            assert (
                metadata[_TMB_COLUMNS].sum(axis=1).equals(metadata["mutations_count"])
            )


@pytest.mark.parametrize(
    ("milder_class", "retained_class", "group"),
    [
        ("Splice_Region", "Missense_Mutation", "Missense"),
        ("Splice_Region", "In_Frame_Del", "In-frame"),
        ("Silent", "Splice_Region", "Splice"),
        ("Missense_Mutation", "Splice_Site", "Splice"),
    ],
)
def test_a_nonsynonymous_class_outranks_splice_region(
    milder_class, retained_class, group
):
    maf = _event_rows(
        {"Hugo_Symbol": "GENE1", "Variant_Classification": milder_class},
        {"Hugo_Symbol": "GENE2", "Variant_Classification": retained_class},
    )
    for rows in (maf, MAF(maf.iloc[::-1])):
        assert rows.counts_by_functional_group.loc["S1", group] == 1
        assert rows.mutations_count["S1"] == 1


def test_sample_totals_agree_with_the_tmb_audit():
    maf = _event_rows(
        {"Hugo_Symbol": "GENE1", "Chromosome": "chr1"},
        {"Hugo_Symbol": "GENE2", "Chromosome": "1"},
        {"Hugo_Symbol": "GENE1", "Tumor_Seq_Allele2": "G"},
        {"Hugo_Symbol": "GENE1", "Chromosome": "chr2"},
    )
    manifest = SampleManifest(
        pd.DataFrame(
            {"patient_id": ["P1"], "eligible": True, "callable_mb": 30.0},
            index=["S1"],
        )
    )

    audited = maf.calculate_tmb_audit(manifest).summary["mutation_count"]

    assert maf.mutations_count.to_dict() == audited.to_dict() == {"S1": 3}


def test_sample_totals_count_every_row_without_a_complete_identity():
    """Such rows cannot be recognised as repeats, and counting must not raise."""
    maf = _event_rows(
        {"Hugo_Symbol": "GENE1"},
        {"Hugo_Symbol": "GENE2"},
        {"Hugo_Symbol": "GENE1", "Chromosome": None},
        {"Hugo_Symbol": "GENE2", "Chromosome": None},
    )
    assert maf.mutations_count.to_dict() == {"S1": 3}
    assert maf.tmb_by_functional_group.loc["S1", "tmb_Missense"] == 3

    without_chromosome = MAF(maf.drop(columns="Chromosome"))
    assert without_chromosome.mutations_count.to_dict() == {"S1": 4}
    assert without_chromosome.tmb_by_functional_group.loc["S1", "tmb_Missense"] == 4
