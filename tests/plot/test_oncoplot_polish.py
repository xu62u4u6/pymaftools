"""Median line on bar tracks and altered-samples text on OncoPlot (issue #101)."""

import matplotlib

matplotlib.use("Agg")

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import ObservationMask, PivotTable
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.Track import BarTrack


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _table(groups=None, counts=None, mutated=None):
    """4 genes; ``mutated`` lists the sample positions with a mutated cell."""
    groups = groups or {"LUAD": 5, "LUSC": 5}
    subtype = [name for name, size in groups.items() for _ in range(size)]
    n = len(subtype)
    cells = np.full((4, n), False, dtype=object)
    for i in range(n) if mutated is None else mutated:
        cells[i % 4, i] = "Missense_Mutation"
    table = PivotTable(
        pd.DataFrame(
            cells,
            index=[f"GENE{i}" for i in range(4)],
            columns=[f"S{i:04d}" for i in range(n)],
        )
    )
    table.sample_metadata["subtype"] = subtype
    table.sample_metadata["mutations_count"] = (
        np.arange(1, n + 1) if counts is None else counts
    )
    table.feature_metadata["freq"] = 0.5
    return table


def _oncoplot(table, figsize=(12, 6)):
    return OncoPlot(table, figsize=figsize).main()


def _median_labels(op):
    return [t for ax in op.fig.axes for t in ax.texts if t.get_text().startswith("Median")]


def _median_line(ax):
    (line,) = [line for line in ax.lines if line.get_linestyle() == "--"]
    return line


def _subtitle(op):
    return [t for t in op.fig.texts if t.get_text().startswith("Altered in")]


def _all_other_texts(op, text):
    """Every visible text of the figure except ``text``."""
    op.fig.canvas.draw()
    return [
        t
        for t in op.fig.findobj(matplotlib.text.Text)
        if t is not text and t.get_text().strip() and t.get_visible()
    ]


def _assert_clear(op, text):
    others = _all_other_texts(op, text)
    box = text.get_window_extent()
    for other in others:
        assert not box.overlaps(other.get_window_extent()), other.get_text()
    page = op.fig.bbox
    assert page.x0 <= box.x0 and box.x1 <= page.x1
    assert page.y0 <= box.y0 and box.y1 <= page.y1


def _assert_inside_axes(text):
    box, axes_box = text.get_window_extent(), text.axes.get_window_extent()
    assert axes_box.x0 - 0.5 <= box.x0 and box.x1 <= axes_box.x1 + 0.5
    assert axes_box.y0 - 0.5 <= box.y0 and box.y1 <= axes_box.y1 + 0.5


# --- median line ------------------------------------------------------------ #


@pytest.mark.parametrize(
    "counts, median, text",
    [
        ([1, 2, 3, 4, 90], 3, "Median: 3"),
        ([1, 2, 3, 4], 2.5, "Median: 2.5"),
        ([1, 2, np.nan, 9], 2, "Median: 2"),
        ([0.01, 0.02, 0.03], 0.02, "Median: 0.02"),
        ([0, 0, 0, 7], 0, "Median: 0"),
    ],
)
def test_median_of_a_single_series(counts, median, text):
    _, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NaN bars warn on their own
        BarTrack(pd.Series(counts), "n", show_median=True).render(ax)
    assert _median_line(ax).get_ydata()[0] == pytest.approx(median)
    assert [t.get_text() for t in ax.texts] == [text]


def test_median_of_a_stack_uses_the_totals():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [10, 0, 1]})
    _, ax = plt.subplots()
    BarTrack(frame, "n", cmap={"a": "red", "b": "blue"}, show_median=True).render(ax)
    assert _median_line(ax).get_ydata()[0] == 4  # totals 11, 2, 4


def test_median_label_clears_tall_rightmost_bars():
    """Flat/tall bars (like the 6-sample example MAF) get headroom so the
    top-right 'Median: ...' label sits in white air above every bar."""
    table = _table(groups={"ALL": 6}, counts=[48, 49, 44, 46, 50, 38])
    op = _oncoplot(table, figsize=(10, 6)).add_bar("mutations_count", show_median=True).render()
    op.fig.canvas.draw()
    (label,) = _median_labels(op)
    ax = label.axes
    label_box = label.get_window_extent()
    for patch in ax.patches:
        bar_box = patch.get_window_extent()
        assert not label_box.overlaps(bar_box), (
            f"Median label {label.get_text()!r} overlapped a bar patch"
        )
    line_y = ax.transData.transform((0, 47.0))[1]
    assert label_box.y0 > line_y


def test_median_on_a_log_axis_sits_at_log1p_and_shows_the_original_value():
    _, ax = plt.subplots()
    BarTrack(np.array([1, 10, 1000]), "n", scale="log", show_median=True).render(ax)
    line_px = ax.transData.transform((0, _median_line(ax).get_ydata()[0]))[1]
    height = (line_px - ax.bbox.y0) / ax.bbox.height
    assert height == pytest.approx(np.log1p(10) / np.log1p(1000))
    assert ax.texts[0].get_text() == "Median: 10"


def test_median_format():
    _, ax = plt.subplots()
    BarTrack([1, 2], "n", show_median=True, median_format="{:.2f}/Mb".format).render(ax)
    assert ax.texts[0].get_text() == "Median: 1.50/Mb"


def test_all_missing_values_draw_no_median():
    _, ax = plt.subplots()
    with pytest.warns(UserWarning, match="NaN"):
        BarTrack([np.nan, np.nan], "n", show_median=True).render(ax)
    assert not ax.lines and not ax.texts


def test_median_needs_a_sample_aligned_track():
    with pytest.raises(ValueError, match="side='top' or 'bottom'"):
        BarTrack([1, 2], "n", side="right", show_median=True)


@pytest.mark.parametrize("side", ["top", "bottom"])
@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize("counts", [None, [9] * 10])  # [9]*10: line at the very top
def test_each_sample_group_has_its_own_median(side, scale, counts):
    table = _table(counts=counts)
    op = _oncoplot(table).add_bar(side=side, scale=scale, show_median=True)
    op.group_samples("subtype", show_n=True).render()
    op.fig.canvas.draw()
    expected = [3, 8] if counts is None else [9, 9]
    labels = _median_labels(op)
    assert [t.get_text() for t in labels] == [f"Median: {m}" for m in expected]
    for label, median in zip(labels, expected):
        line_y = _median_line(label.axes).get_ydata()[0]
        assert line_y == median
        _assert_inside_axes(label)
        _assert_clear(op, label)
        line_px = label.axes.transData.transform((0, line_y))[1]
        box = label.get_window_extent()
        line_end = label.axes.transAxes.transform(
            (_median_line(label.axes).get_xdata()[1], 0)
        )[0]
        crosses = box.y0 < line_px < box.y1 and line_end > box.x0
        assert not crosses, "the line strikes through its label"
    (track,) = [t for t in op.summary()["tracks"] if t["type"] == "BarTrack"]
    assert track["group_medians"] == [
        {"group": "LUAD", "median": expected[0]},
        {"group": "LUSC", "median": expected[1]},
    ]


def test_label_stays_inside_a_narrow_group():
    op = _oncoplot(_table({"rare": 6, "common": 194})).add_bar(show_median=True)
    op.group_samples("subtype").render()
    op.fig.canvas.draw()
    texts = [t for ax in op.fig.axes if ax.lines for t in ax.texts]
    assert [t.get_text() for t in texts] == ["3.5", "Median: 103.5"]
    for text in texts:
        _assert_inside_axes(text)


def test_ungrouped_median_is_in_the_summary():
    op = _oncoplot(_table()).add_bar(show_median=True).render()
    (track,) = [t for t in op.summary()["tracks"] if t["type"] == "BarTrack"]
    assert track["median"] == 5.5
    assert [t.get_text() for t in _median_labels(op)] == ["Median: 5.5"]


# --- altered-samples text --------------------------------------------------- #


@pytest.mark.parametrize("grouped", [False, True])
def test_altered_summary_counts_displayed_samples(grouped):
    op = _oncoplot(_table(mutated=[0, 1, 2, 3, 5, 6, 7])).add_bar()
    if grouped:
        op.group_samples("subtype")
    op.render(show_altered_summary=True)
    (text,) = _subtitle(op)
    assert text.get_text() == "Altered in 7 of 10 samples (70.0%)"
    summary = op.summary()
    assert summary["altered_samples"] == 7
    assert summary["altered_fraction"] == pytest.approx(0.7)


def test_blank_and_text_false_cells_are_wild_type():
    table = _table(mutated=[0, 1])
    table.iloc[0, 5] = ""
    table.iloc[0, 6] = "False"
    op = _oncoplot(table).render(show_altered_summary=True)
    assert op.summary()["altered_samples"] == 2


def test_unobserved_cells_are_not_altered():
    table = _table(mutated=range(8))
    observed = pd.DataFrame(True, index=table.index, columns=table.columns)
    observed.iloc[0, 0] = False  # the only mutated cell of the first sample
    table.observation_mask = ObservationMask(observed)
    op = _oncoplot(table).render(show_altered_summary=True)
    assert _subtitle(op)[0].get_text() == "Altered in 7 of 10 samples (70.0%)"


def test_samples_without_any_observed_gene_warn():
    table = _table()
    observed = pd.DataFrame(True, index=table.index, columns=table.columns)
    observed.iloc[:, 0] = False
    table.observation_mask = ObservationMask(observed)
    with pytest.warns(UserWarning, match="1 of 10 samples have no observed gene"):
        op = _oncoplot(table).render(show_altered_summary=True)
    assert op.summary()["altered_samples"] == 9


@pytest.mark.parametrize("figsize", [(12, 6), (8, 4), (20, 15)])
@pytest.mark.parametrize("figure_title", [None, "One line", "Two\nlines"])
@pytest.mark.parametrize(
    "groups", [None, {"LUAD": 5, "LUSC": 5}, {"a long group name": 3, "another one": 97}]
)
def test_altered_summary_is_clear_of_all_other_text(groups, figure_title, figsize):
    op = _oncoplot(_table(groups), figsize).add_bar(show_median=True)
    op.add_freq(["freq"], style="bar")
    if groups:
        op.group_samples("subtype", show_n=True)
    op.render(show_altered_summary=True)
    if figure_title:
        op.fig.suptitle(figure_title)
    (text,) = _subtitle(op)
    _assert_clear(op, text)


def test_growing_the_figure_keeps_the_plot_size():
    sizes = []
    for shown in (False, True):
        op = _oncoplot(_table(), (8, 4)).add_bar().group_samples("subtype")
        op.render(show_altered_summary=shown)
        box = op.ax_heatmap.get_window_extent()
        sizes.append((box.x0, box.y0, box.width, box.height))
    assert sizes[0] == pytest.approx(sizes[1])


def test_own_figure_keeps_its_size_and_warns_without_room():
    fig = plt.figure(figsize=(8, 4))
    fig.subplots_adjust(top=0.99)
    with pytest.warns(UserWarning, match="past the top of the figure"):
        _oncoplot(_table()).add_bar().render(fig=fig, show_altered_summary=True)
    assert tuple(fig.get_size_inches()) == (8, 4)


def test_continuous_matrix_warns_and_draws_no_summary():
    table = PivotTable(pd.DataFrame(np.linspace(-1, 1, 12).reshape(3, 4)))
    op = OncoPlot(table, figsize=(8, 4)).main(kind="cnv")
    with pytest.warns(UserWarning, match="show_altered_summary=True was ignored"):
        op.render(show_altered_summary=True)
    assert not _subtitle(op)


# --- defaults --------------------------------------------------------------- #


def test_defaults_draw_neither():
    op = _oncoplot(_table()).add_bar().group_samples("subtype").render()
    assert tuple(op.fig.get_size_inches()) == (12, 6)
    assert not _median_labels(op) and not _subtitle(op)
    assert not [line for ax in op.fig.axes for line in ax.lines]
    summary = op.summary()
    assert "altered_samples" not in summary
    assert not any({"median", "group_medians"} & set(t) for t in summary["tracks"])
