"""The interaction heatmap names its test, strata and analysis unit (issue #94)."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import ObservationMask, PivotTable, figure_summary


@pytest.fixture
def table() -> PivotTable:
    """60 samples of 50 patients (P00 to P09 have two samples each)."""
    rng = np.random.default_rng(3)
    table = PivotTable(
        rng.random((5, 60)) < 0.4,
        index=["TP53", "TTN", "MUC16", "CSMD3", "RYR2"],
        columns=[f"S{i:02d}" for i in range(60)],
    )
    table.sample_metadata["patient_id"] = [f"P{i % 50:02d}" for i in range(60)]
    table.sample_metadata["subtype"] = np.where(np.arange(60) % 50 < 20, "X", "Y")
    table.sample_metadata["mutations_count"] = np.arange(60) % 50
    return table


def _draw(table, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, _ = table.plot.somatic_interactions(top=5, **kwargs)
    return fig


def _caption(fig) -> str:
    """Text above the heatmap on one line, with ordinary spaces."""
    ax = fig.axes[0]
    texts = [ax.get_title(), *(text.get_text() for text in ax.texts)]
    return " ".join(" ".join(texts).split())


BURDEN_TEST = "Mantel-Haenszel test stratified by mutation burden (3 bins)"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({}, "Fisher's exact test; n = 60 samples"),
        ({"burden_strata": 3}, f"{BURDEN_TEST}; n = 60 samples"),
        (
            {"strata_col": "subtype"},
            "Mantel-Haenszel test stratified by subtype; n = 60 samples",
        ),
        (
            {"burden_strata": 3, "strata_col": "subtype"},
            f"{BURDEN_TEST} and subtype; n = 60 samples",
        ),
        (
            {"analysis_unit": "patient"},
            "Fisher's exact test; n = 50 patients (60 samples)",
        ),
    ],
)
def test_heatmap_names_test_strata_and_unit(table, arguments, expected):
    fig = _draw(table, **arguments)

    caption = _caption(fig)
    plt.close(fig)

    assert expected in caption
    assert "* FDR < 0.05; grey = not tested" in caption


def test_heatmap_shows_the_burden_bins_that_were_used(table):
    table.sample_metadata["mutations_count"] = 7

    fig = _draw(table, burden_strata=4)

    caption = _caption(fig)
    plt.close(fig)
    assert "mutation burden (1 bin)" in caption


def test_heatmap_n_is_an_upper_limit_when_genes_are_partly_observed(table):
    observed = pd.DataFrame(True, index=table.index, columns=table.columns)
    observed.loc["TP53"] = table.loc["TP53"].to_numpy(dtype=bool)
    table = table.with_scientific_context(observation_mask=ObservationMask(observed))

    fig = _draw(table)

    caption = _caption(fig)
    plt.close(fig)
    assert "n up to 60 samples" in caption


@pytest.mark.parametrize("figsize", [(4, 3.5), (5, 4.5), (8, 7)])
def test_caption_stays_inside_the_figure_and_below_the_title(table, figsize):
    table.sample_metadata["histology $ group"] = table.sample_metadata["subtype"]

    fig = _draw(
        table,
        figsize=figsize,
        burden_strata=3,
        strata_col="histology $ group",
        analysis_unit="patient",
    )

    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    title_box = ax.title.get_window_extent(renderer)
    (caption_box,) = [
        text.get_window_extent(renderer)
        for text in ax.texts
        if "Mantel-Haenszel" in text.get_text()
    ]
    heatmap_top = ax.get_window_extent(renderer).y1
    figure_box = fig.bbox
    plt.close(fig)

    assert heatmap_top < caption_box.y0
    assert caption_box.y1 <= title_box.y0
    for box in (title_box, caption_box):
        assert figure_box.x0 <= box.x0 and box.x1 <= figure_box.x1
        assert box.y1 <= figure_box.y1


@pytest.mark.parametrize("figsize", [(4, 3.5), (5, 4.5), (8, 7)])
def test_gene_labels_do_not_touch_below_a_long_caption(table, figsize):
    fig = _draw(table, figsize=figsize, burden_strata=3, strata_col="subtype")

    fig.canvas.draw()
    ax = fig.axes[0]
    x_boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
    y_boxes = [label.get_window_extent() for label in ax.get_yticklabels()]
    about_one_space = 3 * fig.dpi / 72
    plt.close(fig)

    assert min(b.x0 - a.x1 for a, b in zip(x_boxes, x_boxes[1:])) > about_one_space
    assert min(a.y0 - b.y1 for a, b in zip(y_boxes, y_boxes[1:])) > about_one_space


def test_figure_summary_reports_test_and_unit(table):
    fig = _draw(table, burden_strata=3, strata_col="subtype", analysis_unit="patient")
    record = figure_summary(fig)
    plt.close(fig)

    assert record["test_method"] == "mantel_haenszel"
    assert record["burden_strata_actual"] == 3
    assert record["strata_col"] == "subtype"
    assert record["analysis_unit"] == "patient"
    assert record["n_units"] == 50

    fig = _draw(table)
    record = figure_summary(fig)
    plt.close(fig)

    assert record["test_method"] == "fisher"
    assert record["analysis_unit"] == "sample"
    assert record["n_units"] == 60
    assert any("several samples of one patient" in w for w in record["warnings"])
