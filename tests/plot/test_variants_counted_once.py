"""One MAF reports one number of variants, whatever counts them (#91).

A variant annotated to two genes has two rows. Everything that counts variants
regardless of gene counts it once; gene-level results keep both genes.
"""

from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.cli import main as cli_main
from pymaftools.plot import wes


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _events(*rows: tuple) -> pd.DataFrame:
    """Rows of (sample, gene, position, class, type, ref, alt, t_alt_count)."""
    frame = pd.DataFrame(
        rows,
        columns=[
            "sample_ID",
            "Hugo_Symbol",
            "Start_Position",
            "Variant_Classification",
            "Variant_Type",
            "Reference_Allele",
            "Tumor_Seq_Allele2",
            "t_alt_count",
        ],
    )
    return frame.assign(
        Tumor_Sample_Barcode=frame["sample_ID"],
        Chromosome="chr1",
        End_Position=frame["Start_Position"],
        Tumor_Seq_Allele1=frame["Reference_Allele"],
        t_depth=100,
    )


_ONCE = _events(
    ("S1", "GENE1", 1_000, "Missense_Mutation", "SNP", "C", "T", 10),
    ("S1", "GENE1", 90_000, "Silent", "SNP", "C", "A", 20),
    ("S1", "GENE3", 200_000, "Frame_Shift_Del", "DEL", "CA", "-", 30),
    ("S2", "GENE1", 1_000, "Missense_Mutation", "SNP", "C", "T", 40),
    ("S2", "GENE3", 50_000, "Nonsense_Mutation", "SNP", "G", "A", 50),
)
"""Five variants, one row each."""

_REPEATED = pd.concat(
    [
        _ONCE.iloc[[0]].assign(
            Hugo_Symbol="GENE2", Variant_Classification="Splice_Region"
        ),
        _ONCE,
        _ONCE.iloc[[1, 2]].assign(Hugo_Symbol="GENE2", Variant_Classification="Intron"),
    ],
    ignore_index=True,
)
"""The same five variants; three are also annotated, more mildly, to GENE2."""


def _maf(frame: pd.DataFrame) -> MAF:
    return MAF(frame).change_index_level()


def _barcode_only(frame: pd.DataFrame) -> pd.DataFrame:
    """A plain DataFrame that names its samples in Tumor_Sample_Barcode."""
    return frame.drop(columns="sample_ID")


def _bar_heights(ax) -> list:
    return [[bar.get_height() for bar in container] for container in ax.containers]


def _rainfall_points(fig) -> list:
    points = [collection.get_offsets() for collection in fig.axes[0].collections]
    return np.vstack(points).tolist()


_VARIANT_COUNTS = {
    "mutation_burden_by_class": lambda maf: wes.mutation_burden_by_class(maf).to_dict(),
    "summarize_titv": lambda maf: wes.summarize_titv(maf).to_dict(),
    "plot_titv": lambda maf: _bar_heights(wes.plot_titv(maf, fraction=False).axes[0]),
    "plot_sample_burden": lambda maf: _bar_heights(wes.plot_sample_burden(maf).axes[0]),
    "plot_mutation_composition": lambda maf: _bar_heights(
        wes.plot_mutation_composition(maf).axes[0]
    ),
    "plot_snv_spectrum": lambda maf: _bar_heights(wes.plot_snv_spectrum(maf).axes[0]),
    "plot_vaf": lambda maf: _bar_heights(wes.plot_vaf(maf).axes[0]),
    "plot_rainfall": lambda maf: _rainfall_points(wes.plot_rainfall(maf, sample="S1")),
    "plot_rainfall_by_class": lambda maf: _rainfall_points(
        wes.plot_rainfall(maf, sample="S1", color_by="variant_classification")
    ),
}


@pytest.mark.parametrize("prepare", [_maf, _barcode_only])
@pytest.mark.parametrize("name", _VARIANT_COUNTS)
def test_variant_counts_ignore_further_gene_annotations(name, prepare):
    count = _VARIANT_COUNTS[name]
    expected = count(prepare(_ONCE))
    assert count(prepare(_REPEATED)) == expected
    assert count(prepare(_REPEATED.iloc[::-1])) == expected


def test_one_maf_reports_one_total():
    maf = _maf(_REPEATED)

    overview = maf.plot.overview()
    [subtitle] = [t.get_text() for t in overview.texts if "samples" in t.get_text()]
    burden = np.sum(_bar_heights(maf.plot.sample_burden().axes[0]))
    totals = {
        "overview": int(re.search(r"([\d,]+) variants", subtitle).group(1)),
        "summary_stats": maf.summary_stats()["variants"],
        "burden bars": int(burden),
        "burden by class": int(wes.mutation_burden_by_class(maf).to_numpy().sum()),
        "mutations_count": int(maf.mutations_count.sum()),
        "tmb columns": int(maf.tmb_by_functional_group.to_numpy().sum()),
    }

    assert set(totals.values()) == {5}, totals


def test_summary_stats_keep_every_gene():
    stats = _maf(_REPEATED).summary_stats()
    once = _maf(_ONCE).summary_stats()

    assert stats.pop("genes_mutated") == 3
    assert once.pop("genes_mutated") == 2
    assert stats == once


def test_gene_level_results_keep_both_genes():
    maf = _maf(_REPEATED)
    assert wes.top_mutated_genes(maf).to_dict() == {"GENE1": 2, "GENE3": 2, "GENE2": 1}
    top_genes = maf.plot.top_genes().axes[0]
    assert "Top 3 of 3 mutated genes" in top_genes.get_title()
    compared = maf.compare_cohorts(maf).set_index("gene")
    assert compared["Cohort1_mutated"].to_dict() == {"GENE1": 2, "GENE2": 1, "GENE3": 2}


def test_vaf_groups_count_a_variant_once_in_each_group():
    densities = _maf(_REPEATED).plot.vaf(by="Hugo_Symbol").axes[0]
    labels = [text.get_text() for text in densities.get_legend().get_texts()]
    assert labels == ["GENE1", "GENE2", "GENE3"]

    copies = _REPEATED.assign(caller="A")
    grouped = wes.plot_vaf(copies, by="caller").axes[0]
    expected = wes.plot_vaf(_ONCE.assign(caller="A"), by="caller").axes[0]
    assert _bar_heights(grouped) == _bar_heights(expected)


def _run_of_variants(n_variants: int, spacing: int) -> pd.DataFrame:
    """SNVs ``spacing`` bp apart, each annotated to two overlapping genes."""
    return _events(
        *[
            ("S1", gene, 1_000 + number * spacing, "Silent", "SNP", "C", "T", 10)
            for number in range(n_variants)
            for gene in ("GENE1", "GENE2")
        ]
    )


@pytest.mark.parametrize("prepare", [_maf, _barcode_only])
def test_overlapping_genes_do_not_create_a_kataegis_cluster(prepare):
    # Three variants: six rows, with a mean row distance far below 1 kb.
    maf = prepare(_run_of_variants(3, spacing=900))

    assert wes.detect_kataegis(maf).empty
    assert wes.detect_kataegis(maf, snv_only=False).empty
    fig = wes.plot_rainfall(maf)
    assert fig.kataegis_clusters.empty
    assert "3 variants" in fig.axes[0].get_title()
    assert fig.pymaftools_summary["n_events"] == 3
    assert fig.pymaftools_summary["n_plotted_distances"] == 2


def test_a_real_kataegis_cluster_counts_variants_and_lists_both_genes():
    [cluster] = (
        _maf(_run_of_variants(7, spacing=200)).detect_kataegis().to_dict("records")
    )
    assert cluster["n_mutations"] == 7
    assert cluster["mean_inter_mutation_distance"] == 200.0
    assert cluster["median_inter_mutation_distance"] == 200.0
    assert cluster["genes"] == "GENE1,GENE2"


def test_different_alleles_at_one_position_stay_separate_variants():
    maf = _maf(
        _events(
            ("S1", "GENE1", 100, "Missense_Mutation", "SNP", "C", "T", 10),
            ("S1", "GENE1", 100, "Missense_Mutation", "SNP", "C", "G", 10),
        )
    )
    assert maf.summary_stats()["variants"] == 2


def test_frames_without_a_variant_identity_count_every_row():
    frame = pd.DataFrame(
        {
            "Tumor_Sample_Barcode": ["S1", "S1"],
            "Variant_Classification": ["Silent", "Silent"],
            "Variant_Type": ["SNP", "SNP"],
        }
    )
    assert wes.mutation_burden_by_class(frame).loc["S1", "Silent"] == 2
    composition = wes.plot_mutation_composition(
        frame.drop(columns="Tumor_Sample_Barcode")
    )
    assert _bar_heights(composition.axes[0]) == [[2]]


def test_base_change_table_counts_variants_once():
    repeated = _maf(_REPEATED).to_base_change_pivot_table()
    once = _maf(_ONCE).to_base_change_pivot_table()
    pd.testing.assert_frame_equal(pd.DataFrame(repeated), pd.DataFrame(once))
    pd.testing.assert_frame_equal(repeated.sample_metadata, once.sample_metadata)


def test_sigprofiler_input_lists_variants_once(tmp_path):
    _maf(_REPEATED).to_sigprofiler(tmp_path / "input.tsv")
    written = pd.read_csv(tmp_path / "input.tsv", sep="\t")
    assert len(written) == 5
    assert written["Variant_Classification"].tolist() == list(
        _ONCE["Variant_Classification"]
    )


def test_cli_inspect_counts_variants_once(tmp_path, capsys):
    path = tmp_path / "cohort.maf"
    _REPEATED.drop(columns="sample_ID").to_csv(path, sep="\t", index=False)

    assert cli_main(["inspect", str(path), "--json"]) == 0

    record = json.loads(capsys.readouterr().out)
    assert record["n_events"] == 5
    assert record["n_nonsynonymous_events"] == 4
    assert sum(record["variant_classification_counts"].values()) == 5
    assert record["n_genes"] == 3
    assert record["ingest_report"]["n_rows"] == 8
