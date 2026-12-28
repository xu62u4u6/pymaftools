"""Volcano plot: contrast legend, symmetric axis, label placement, summary."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pymaftools.core.ExpressionTable import ExpressionTable


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _table(n_genes=200, n_deg=12):
    rng = np.random.default_rng(3)
    values = rng.normal(6, 0.6, (n_genes, 20))
    values[:n_deg, 10:] += 4
    values[n_deg : n_deg + 3, 10:] -= 2
    table = ExpressionTable(
        pd.DataFrame(
            values,
            index=[f"GENE{i}" for i in range(n_genes)],
            columns=[f"S{i}" for i in range(20)],
        )
    )
    table.sample_metadata["subtype"] = ["LUAD"] * 10 + ["LUSC"] * 10
    return table


def _legend_texts(ax):
    return {text.get_text() for text in ax.get_legend().get_texts()}


def _labels(ax):
    return [text for text in ax.texts if text.get_text()]


@pytest.mark.parametrize("method", ["welch", "student", "mann_whitney"])
def test_differential_expression_to_volcano(method):
    table = _table()
    table.differential_expression("subtype", "LUSC", "LUAD", method=method)
    plotter = table.plot
    ax = plotter.volcano()

    assert _legend_texts(ax) == {
        "Up in LUSC (n=12)",
        "Up in LUAD (n=3)",
        "NS (n=185)",
    }
    left, right = ax.get_xlim()
    assert left == pytest.approx(-right)
    summary = plotter.summary()
    assert (summary["n_up"], summary["n_down"], summary["n_ns"]) == (12, 3, 185)
    assert summary["contrast"]["method"] == method
    assert len(summary["labelled_genes"]) == 10
    assert summary["labelled_genes"] == [t.get_text() for t in _labels(ax)]
    assert summary["warnings"] == []


def test_labels_are_italic_and_do_not_overlap():
    table = _table()
    table.differential_expression("subtype", "LUSC", "LUAD")
    ax = table.plot.volcano(top_n=15)
    ax.figure.canvas.draw()

    labels = _labels(ax)
    # Text.get_window_extent leaves out the zero-length annotation arrow.
    boxes = [matplotlib.text.Text.get_window_extent(label) for label in labels]
    assert len(boxes) == 15
    legend_box = ax.get_legend().get_window_extent()
    for i, box in enumerate(boxes):
        assert labels[i].get_fontstyle() == "italic"
        assert not any(box.overlaps(other) for other in boxes[i + 1 :])
        assert not box.overlaps(legend_box)
        assert not box.contains(*ax.transData.transform(labels[i].xy))


def test_without_contrast_legend_falls_back_to_up_and_down():
    table = _table(n_genes=3, n_deg=0)
    table.feature_metadata["log2FoldChange"] = [2.0, -3.0, np.nan]
    table.feature_metadata["padj"] = [0.01, 0.01, np.nan]
    table.feature_metadata["gene_name"] = ["TP53", None, "EGFR"]
    plotter = table.plot
    ax = plotter.volcano(symmetric_x=False)

    assert _legend_texts(ax) == {"Up (n=1)", "Down (n=1)", "NS (n=0)"}
    assert {t.get_text() for t in _labels(ax)} == {"TP53", "GENE1"}
    summary = plotter.summary()
    assert summary["n_not_drawn"] == 1
    assert "not drawn" in summary["warnings"][0]


def test_nothing_to_draw_raises():
    table = _table()
    table.feature_metadata["log2FoldChange"] = 1.0
    table.feature_metadata["padj"] = np.nan
    with pytest.raises(ValueError, match="nothing to draw"):
        table.plot.volcano()


def test_save_path_defaults_to_300_dpi(tmp_path):
    table = _table()
    table.differential_expression("subtype", "LUSC", "LUAD")
    path = tmp_path / "volcano.png"
    table.plot.volcano(save_path=str(path), figsize=(4, 3))
    with Image.open(path) as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=1)
