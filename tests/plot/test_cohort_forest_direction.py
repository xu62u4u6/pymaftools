import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pymaftools.plot.wes import compare_cohorts, plot_cohort_comparison_forest


def _cohort(mutated_in_gene, sample_count=10):
    """``mutated_in_gene[g]`` of ``sample_count`` samples carry gene ``g``."""
    rows = [
        {"sample_ID": f"s{i}", "Hugo_Symbol": gene}
        for gene, mutated in mutated_in_gene.items()
        for i in range(mutated)
    ]
    rows += [
        {"sample_ID": f"s{i}", "Hugo_Symbol": "EVERY"} for i in range(sample_count)
    ]
    return pd.DataFrame(rows)


def _result(first, second, names=("Alpha", "Beta")):
    return compare_cohorts(
        _cohort(first),
        _cohort(second),
        cohort1_name=names[0],
        cohort2_name=names[1],
    )


def _side_labels(fig):
    """Display x of the OR=1 line and the boxes of the two side labels."""
    fig.draw_without_rendering()
    ax = fig.axes[0]
    line_x = ax.transData.transform((1.0, 0))[0]
    boxes = {
        name: text.get_window_extent()
        for text in ax.texts
        for name in ("Alpha", "Beta")
        if name in text.get_text()
    }
    return ax, line_x, boxes


def test_odds_ratio_above_one_favours_the_first_cohort():
    # 8/10 versus 2/10: (8 / 2) / (2 / 8) = 16.
    result = _result({"G": 8}, {"G": 2}).set_index("gene")
    assert result.loc["G", "odds_ratio"] == pytest.approx(16.0)


@pytest.mark.parametrize(
    "first, second",
    [
        ({"G": 8, "H": 2}, {"G": 2, "H": 8}),  # both directions
        ({"G": 9}, {"G": 1}),  # every finite ratio above 1
        ({"G": 1}, {"G": 9}),  # every finite ratio below 1
    ],
)
def test_forest_names_each_side_of_one(first, second):
    result = _result(first, second)
    fig = plot_cohort_comparison_forest(result)
    ax, line_x, boxes = _side_labels(fig)
    assert boxes["Alpha"].x0 > line_x
    assert boxes["Beta"].x1 < line_x
    axes_box = ax.get_window_extent()
    assert boxes["Beta"].x0 >= axes_box.x0 - 1
    assert boxes["Alpha"].x1 <= axes_box.x1 + 1
    assert boxes["Alpha"].y1 <= ax.title.get_window_extent().y0
    plt.close(fig)


def test_forest_sides_follow_the_cohorts_not_the_column_order():
    result = _result({"G": 8}, {"G": 2})
    result = result[sorted(result.columns, reverse=True)]
    fig = plot_cohort_comparison_forest(result)
    _, line_x, boxes = _side_labels(fig)
    assert boxes["Alpha"].x0 > line_x > boxes["Beta"].x1
    plt.close(fig)


def test_forest_does_not_guess_cohorts_from_column_order():
    result = _result({"G": 8}, {"G": 2})
    result.attrs = {}  # e.g. a result reloaded from CSV
    assert {"Alpha_mutated", "Beta_mutated"} <= set(result.columns)
    with pytest.warns(UserWarning, match="compare_cohorts"):
        fig = plot_cohort_comparison_forest(result)
    assert len(fig.axes[0].texts) == 0
    plt.close(fig)


def test_forest_draws_without_labels_when_names_do_not_fit():
    names = ("A" * 60, "B" * 60)
    result = _result({"G": 8}, {"G": 2}, names=names)
    match = (
        f"above 1 favours '{names[0]}'.*below 1 favours '{names[1]}'"
        ".*figsize.*cohort1_name"
    )
    with pytest.warns(UserWarning, match=match):
        fig = plot_cohort_comparison_forest(result, figsize=(4, 3))
    result.attrs = {}
    with pytest.warns(UserWarning):
        unlabelled = plot_cohort_comparison_forest(result, figsize=(4, 3))
    ax, reference = fig.axes[0], unlabelled.axes[0]
    assert len(ax.texts) == 0
    assert ax.get_xlim() == pytest.approx(reference.get_xlim())
    assert ax.get_position().bounds == pytest.approx(reference.get_position().bounds)
    plt.close("all")


def _markers(ax):
    """``{legend label: (x of the marked genes, x direction of the triangle)}``."""
    markers = {}
    for points in ax.collections:
        if points.get_label().startswith("OR = "):
            corners = {tuple(v) for v in points.get_paths()[0].vertices.round(6)}
            xs = [x for x, _ in corners]
            tip_is_right = xs.count(max(xs)) == 1  # one corner on the tip side
            markers[points.get_label()] = (
                list(points.get_offsets()[:, 0]),
                "right" if tip_is_right else "left",
            )
    return markers


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ({"Z": 0, "I": 5}, {"Z": 5, "I": 0}, {"0": "left", "inf": "right"}),
        ({"Z": 0}, {"Z": 5}, {"0": "left"}),
        ({"I": 5}, {"I": 0}, {"inf": "right"}),
        ({"G": 5}, {"G": 2}, {}),
    ],
)
def test_capped_triangles_point_the_way_of_the_ratio(first, second, expected):
    fig = plot_cohort_comparison_forest(_result(first, second))
    ax = fig.axes[0]
    markers = _markers(ax)
    assert {label: way for label, (_, way) in markers.items()} == {
        f"OR = {value} (capped)": way for value, way in expected.items()
    }
    for positions, way in markers.values():
        assert all((x > 1) == (way == "right") for x in positions)
    legend = ax.get_legend()
    shown = [text.get_text() for text in legend.get_texts()] if legend else []
    assert shown == list(markers)
    plt.close(fig)
