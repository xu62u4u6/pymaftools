"""plot_titv(): Ti/Tv per sample and compact sample labels (#110)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pymaftools import MAF
from pymaftools.plot.summary import figure_summary
from pymaftools.plot.wes import _short_sample_labels, summarize_titv
from pymaftools.provenance import to_json


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _maf(alleles):
    """One C>alt SNP per letter; ``alleles`` maps a sample to its alt alleles."""
    rows = [(sample, alt) for sample, alts in alleles.items() for alt in alts]
    return MAF(
        {
            "sample_ID": [sample for sample, _ in rows],
            "Tumor_Seq_Allele2": [alt for _, alt in rows],
            "Reference_Allele": "C",
            "Chromosome": "1",
            "Start_Position": range(len(rows)),
            "Variant_Type": "SNP",
        }
    )


_BARCODES = ["TCGA-05-4244-01A-01D-1105-08", "TCGA-05-4249-01A-01D-1931-08"]


def test_summarize_titv_per_sample():
    maf = _maf({"S1": "TTTA", "S2": "TT", "S3": "AG"})
    table = summarize_titv(maf, per_sample=True)

    assert table["Ti"].tolist() == [3, 2, 0]
    assert table["Tv"].tolist() == [1, 0, 2]
    assert table["TiTv"].tolist() == [3.0, np.inf, 0.0]
    assert summarize_titv(maf).equals(table.drop(columns=["Ti", "Tv", "TiTv"]))


@pytest.mark.parametrize("fraction", [True, False])
def test_ratio_above_each_bar(fraction):
    fig = _maf({"S1": "TTTA", "S2": "TT", "S3": "AG"}).plot.titv(fraction=fraction)
    ax = fig.axes[0]

    assert [t.get_text() for t in ax.texts[:3]] == ["3.00", "\u221e", "0.00"]
    tops = [1, 1, 1] if fraction else [4, 2, 2]
    assert [t.xy[1] for t in ax.texts[:3]] == pytest.approx(tops)
    assert "median Ti/Tv = 3.00" in ax.texts[3].get_text()


def test_labels_are_shortened_and_full_names_kept_in_the_summary():
    maf = _maf(dict.fromkeys(_BARCODES, "TA"))
    fig = maf.plot.titv()
    labels = [label.get_text() for label in fig.axes[0].get_xticklabels()]
    assert labels == ["TCGA-05-4244", "TCGA-05-4249"]
    summary = figure_summary(fig)
    assert summary["samples"] == _BARCODES
    assert summary["titv_ratio"] == {name: 1.0 for name in _BARCODES}
    to_json(summary)

    full = maf.plot.titv(shorten_labels=False).axes[0]
    assert [label.get_text() for label in full.get_xticklabels()] == _BARCODES


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (_BARCODES, ["TCGA-05-4244", "TCGA-05-4249"]),
        (
            ["TCGA-05-4244-01A-01D", "TCGA-05-4244-11A-01D"],
            ["TCGA-05-4244-01A", "TCGA-05-4244-11A"],
        ),
        (["P1_tumor", "P2_tumor"], ["P1", "P2"]),
        (["A1", "B1"], ["A1", "B1"]),
        (["tumor", "P1_tumor"], ["tumor", "P1_tumor"]),
        (["P1_tumor"], ["P1_tumor"]),
        ([1, 2], ["1", "2"]),
    ],
)
def test_short_labels_stay_distinct(samples, expected):
    assert _short_sample_labels(samples) == expected


@pytest.mark.parametrize(("n_samples", "drawn"), [(40, True), (120, False)])
def test_ratio_labels_never_overlap(n_samples, drawn):
    fig = _maf({f"S{i:03d}": "TTA" for i in range(n_samples)}).plot.titv()
    ax = fig.axes[0]
    assert fig.pymaftools_summary["ratio_labels_drawn"] is drawn
    fig.draw_without_rendering()
    boxes = [t.get_window_extent() for t in ax.texts[:-1] if t.get_visible()]
    assert len(boxes) == (n_samples if drawn else 0)
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    subtitle = ax.texts[-1].get_window_extent()
    assert all(box.y1 <= subtitle.y0 for box in boxes)
    assert subtitle.y1 <= ax.title.get_window_extent().y0


def test_ax_and_save_path(tmp_path):
    _, ax = plt.subplots()
    path = tmp_path / "titv.png"
    assert _maf({"S1": "TA", "S2": "TT"}).plot.titv(ax=ax, save_path=path) is ax
    assert path.stat().st_size > 0
    # The legend sits beside the bars, not on top of them.
    legend = ax.get_legend().get_window_extent()
    assert legend.x0 >= ax.get_window_extent().x1
