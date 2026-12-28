"""plot_vaf(): typos fail, and genes get readable strips (#110)."""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.plot import wes
from pymaftools.plot.summary import figure_summary


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _maf():
    genes = ["TP53"] * 4 + ["KRAS"] * 3 + ["EGFR"] * 2 + ["TTN"] * 2 + ["ALK"]
    n = len(genes)
    return MAF(
        {
            "Hugo_Symbol": genes,
            "sample_ID": "S1",
            "Chromosome": "1",
            "Start_Position": range(n),
            "Reference_Allele": "C",
            "Tumor_Seq_Allele2": "T",
            "Variant_Classification": "Missense_Mutation",
            "t_alt_count": range(5, 5 + 5 * n, 5),
            "t_depth": 100,
        }
    )


def _tick_labels(ax):
    return [label.get_text() for label in ax.get_xticklabels()]


@pytest.mark.parametrize("argument", ["vaf_col", "by"])
def test_unknown_column_raises_and_lists_columns(argument):
    with pytest.raises(ValueError, match="'nope'.*t_alt_count"):
        _maf().plot.vaf(**{argument: "nope"})


def test_top_draws_one_strip_with_median_and_n_per_gene():
    fig = _maf().plot.vaf(top=3)
    ax = fig.axes[0]

    assert _tick_labels(ax) == ["TP53", "KRAS", "EGFR"]
    assert {label.get_fontstyle() for label in ax.get_xticklabels()} == {"italic"}
    assert [t.get_text() for t in ax.texts[:3]] == ["n=4", "n=3", "n=2"]
    assert ax.get_ylim() == pytest.approx((-0.02, 1.02))
    medians = [
        bar.get_segments()[0][0][1]
        for bar in ax.collections
        if hasattr(bar, "get_segments")
    ]
    assert medians == pytest.approx([0.125, 0.30, 0.425])
    summary = figure_summary(fig)
    assert summary["layout"] == "gene_strips"
    assert summary["n_variants"] == {"TP53": 4, "KRAS": 3, "EGFR": 2}


def test_genes_keep_their_order_and_missing_ones_warn():
    with pytest.warns(UserWarning, match=r"not drawn: \['BRAF'\]"):
        fig = _maf().plot.vaf(genes=["EGFR", "BRAF", "TP53"])
    assert _tick_labels(fig.axes[0]) == ["EGFR", "TP53"]


def test_only_missing_genes_raise():
    with pytest.raises(ValueError, match="BRAF.*TP53"):
        _maf().plot.vaf(genes=["BRAF"])


@pytest.mark.parametrize(
    "arguments",
    [{"genes": ["TP53"], "top": 2}, {"top": 0}, {"top": 2, "by": "sample_ID"}],
)
def test_conflicting_gene_arguments_raise(arguments):
    with pytest.raises(ValueError):
        _maf().plot.vaf(**arguments)


def test_grouping_by_many_genes_draws_strips():
    fig = _maf().plot.vaf(by="Hugo_Symbol")
    assert fig.pymaftools_summary["layout"] == "gene_strips"
    assert len(_tick_labels(fig.axes[0])) == 5


def test_gene_strips_count_a_variant_once_per_gene():
    maf = _maf()
    copies = MAF(pd.concat([maf, maf, maf.assign(Hugo_Symbol="NEW")]))
    summary = copies.plot.vaf(top=2).pymaftools_summary
    assert summary["n_variants"] == {"NEW": 12, "TP53": 4}


def test_default_stays_a_histogram():
    fig = _maf().plot.vaf()
    assert fig.pymaftools_summary["layout"] == "histogram"
    assert sum(bar.get_height() for bar in fig.axes[0].patches) == 12


def test_n_labels_do_not_overlap_for_many_genes():
    n = 60
    maf = MAF(
        {
            "Hugo_Symbol": [f"GENE{i}" for i in range(n)],
            "sample_ID": "S1",
            "VAF": np.linspace(0, 1, n),
        }
    )
    fig = maf.plot.vaf(top=n)
    fig.draw_without_rendering()
    boxes = [t.get_window_extent() for t in fig.axes[0].texts[:n] if t.get_visible()]
    assert len(boxes) == n
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))


@pytest.mark.parametrize("arguments", [{}, {"top": 2}, {"by": "sample_ID"}])
def test_ax_and_save_path(arguments, tmp_path):
    _, ax = plt.subplots()
    path = tmp_path / "vaf.png"
    assert _maf().plot.vaf(ax=ax, save_path=path, **arguments) is ax
    assert path.stat().st_size > 0
    assert ax.pymaftools_summary["plot_type"] == "vaf"


@pytest.mark.parametrize("name", ["vaf", "titv"])
def test_accessor_signature_matches_the_function(name):
    accessor = inspect.signature(getattr(MAF.plot.fget(_maf()), name)).parameters
    function = inspect.signature(getattr(wes, f"plot_{name}")).parameters
    assert {k: (p.kind, p.default) for k, p in accessor.items()} == {
        k: (p.kind, p.default) for k, p in function.items() if k != "maf"
    }
    assert {"ax", "save_path", "dpi"} <= set(accessor)
    assert accessor["dpi"].default == 300
