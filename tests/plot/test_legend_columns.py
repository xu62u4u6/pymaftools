"""Legends in several columns (issue #78).

A legend that is taller than its axis used to run off the figure. These tests
check what a reader needs: every entry is there once, next to its own title,
and nothing is printed on top of anything else.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.transforms import Bbox

from pymaftools.core.PivotTable import PivotTable
from pymaftools.plot.BasePlot import BasePlot
from pymaftools.plot.LegendManager import LegendManager
from pymaftools.plot.OncoPlot import OncoPlot


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


CATEGORY_COUNTS = {"Mutation": 9, "Subtype": 3, "Stage": 8, "Smoking status": 4}


def _manager(category_counts=None, numeric=("Age", "Tumour purity")):
    manager = LegendManager()
    for name, count in (category_counts or CATEGORY_COUNTS).items():
        manager.add_legend(
            name, {f"{name} category {i}": "#888888" for i in range(count)}
        )
    for name in numeric:
        manager.add_numeric_legend(name, "Blues", 0.0, 100.0)
    return manager


def _axis(width, height):
    return plt.figure(figsize=(width, height)).add_axes((0.05, 0.02, 0.9, 0.96))


def _blocks(ax):
    """Drawn legends as ``[(title, entries, display bbox)]`` in drawing order.

    ``entries`` are the item labels, or the two tick labels of a colorbar.
    """
    ax.figure.canvas.draw()
    swatches = {
        round(patch.get_y() + patch.get_height() / 2, 9): [] for patch in ax.patches
    }
    for patch in ax.patches:
        swatches[round(patch.get_y() + patch.get_height() / 2, 9)].append(patch)
    blocks = []
    for text in ax.texts:
        box = text.get_window_extent()
        if text.get_fontweight() == "bold":
            blocks.append([text.get_text(), [], [box]])
            continue
        x, y = text.get_position()
        beside = [p for p in swatches[round(y, 9)] if p.get_x() < x]
        swatch = max(beside, key=lambda patch: patch.get_x())
        blocks[-1][1].append(text.get_text())
        blocks[-1][2] += [box, swatch.get_window_extent()]
    numeric = [block for block in blocks if not block[1]]
    assert len(numeric) == len(ax.child_axes)
    for block, colorbar in zip(numeric, ax.child_axes):
        block[1] += [label.get_text() for label in colorbar.get_xticklabels()]
        block[2].append(colorbar.get_tightbbox())
    return [(title, entries, Bbox.union(boxes)) for title, entries, boxes in blocks]


def _assert_apart(blocks):
    for index, (title, _entries, box) in enumerate(blocks):
        for other_title, _other_entries, other_box in blocks[index + 1 :]:
            assert not box.overlaps(other_box), (title, other_title)


def _column_starts(ax):
    return sorted({text.get_position()[0] for text in ax.texts if _is_title(text)})


def _is_title(text):
    return text.get_fontweight() == "bold"


# --- LegendManager ---------------------------------------------------------- #


def test_one_column_keeps_the_positions_it_always_had():
    ax = _axis(3, 12)
    _manager({"First": 2, "Second": 1}, numeric=["Age"]).plot_legends(ax=ax)
    positions = [text.get_position() for text in ax.texts]
    expected = [
        (0.05, 0.95),  # First
        (0.14, 0.90),
        (0.14, 0.865),
        (0.05, 0.80),  # Second
        (0.14, 0.75),
        (0.05, 0.685),  # Age
    ]
    np.testing.assert_allclose(positions, expected)
    np.testing.assert_allclose([p.get_x() for p in ax.patches], 0.05)
    np.testing.assert_allclose([p.get_width() for p in ax.patches], 0.06)
    assert ax.get_xlim() == (0, 1)
    (colorbar,) = ax.child_axes
    ax.figure.canvas.draw()
    box = colorbar.get_window_extent().transformed(ax.transAxes.inverted())
    np.testing.assert_allclose(box.bounds, (0.05, 0.613, 0.55, 0.022), atol=1e-6)


def test_auto_is_one_plain_column_while_everything_fits(recwarn):
    plain, auto = _axis(3, 12), _axis(3, 12)
    _manager({"Mutation": 9, "Subtype": 3}).plot_legends(ax=plain)
    _manager({"Mutation": 9, "Subtype": 3}).plot_legends(ax=auto, ncols="auto")
    assert [t.get_position() for t in auto.texts] == [
        t.get_position() for t in plain.texts
    ]
    assert not recwarn


@pytest.mark.parametrize("ncols", [2, 3, 4, "auto"])
@pytest.mark.parametrize("size", [(3, 4), (8, 4), (8, 9)])
def test_columns_never_overlap_and_keep_the_reading_order(size, ncols):
    ax = _axis(*size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 2 columns are too few on a short axis
        _manager().plot_legends(ax=ax, ncols=ncols)
    blocks = _blocks(ax)
    _assert_apart(blocks)
    assert [title for title, _, _ in blocks] == [
        *CATEGORY_COUNTS,
        "Age",
        "Tumour purity",
    ]
    starts = [text.get_position()[0] for text in ax.texts if _is_title(text)]
    assert starts == sorted(starts)
    if ncols != "auto":
        assert len(set(starts)) == ncols


def test_auto_opens_columns_until_a_short_axis_holds_everything(recwarn):
    ax = _axis(8, 4)
    _manager().plot_legends(ax=ax, ncols="auto")
    assert len(_column_starts(ax)) > 1
    assert not recwarn
    floor = ax.get_window_extent().y0
    for title, entries, box in _blocks(ax):
        assert len(entries) == CATEGORY_COUNTS.get(title, 2)  # a colorbar has 2 ticks
        assert box.y0 >= floor


def test_a_legend_longer_than_a_column_continues_under_its_title(recwarn):
    ax = _axis(8, 3)
    _manager({"Centre": 30}, numeric=["Age"]).plot_legends(ax=ax, ncols="auto")
    blocks = _blocks(ax)
    _assert_apart(blocks)
    titles = [title for title, _, _ in blocks]
    assert titles[0] == "Centre"
    assert set(titles[1:-1]) == {"Centre (cont.)"}
    assert titles[-1] == "Age"
    drawn = [entry for _title, entries, _box in blocks[:-1] for entry in entries]
    assert drawn == [f"Centre category {i}" for i in range(30)]
    assert not recwarn


def test_a_fixed_number_of_columns_never_cuts_a_legend():
    ax = _axis(8, 3)
    with pytest.warns(UserWarning, match="does not fit"):
        _manager({"Centre": 30}, numeric=["Age"]).plot_legends(ax=ax, ncols=2)
    assert [title for title, _, _ in _blocks(ax)] == ["Centre", "Age"]


def test_overflow_warning_names_the_fix_only_when_there_is_one():
    with pytest.warns(UserWarning, match='does not fit.*legend_ncols="auto"'):
        _manager().plot_legends(ax=_axis(3, 3))
    with pytest.warns(UserWarning, match='does not fit.*legend_ncols="auto"'):
        _manager().plot_legends(ax=_axis(3, 3), ncols=2)
    with pytest.warns(UserWarning, match="does not fit") as caught:
        _manager().plot_legends(ax=_axis(3, 0.3), ncols="auto")
    assert "legend_ncols" not in str(caught[0].message)


@pytest.mark.parametrize("ncols", [0, -1, 1.5, "all", None, True])
def test_unknown_column_counts_are_rejected(ncols):
    with pytest.raises(ValueError, match='legend_ncols="auto"'):
        _manager().plot_legends(ax=_axis(3, 6), ncols=ncols)


def test_base_plot_forwards_the_column_count():
    plot = BasePlot()
    plot.legend_manager = _manager()
    plot.ax_legend = _axis(8, 9)
    plot.plot_all_legends(legend_ncols=3)
    assert len(_column_starts(plot.ax_legend)) == 3


# --- OncoPlot --------------------------------------------------------------- #

CLINICAL = ["subtype", "sex", "stage", "smoking", "vital_status", "centre", "age"]


def _table(n_samples=20, n_genes=5):
    rng = np.random.default_rng(1)
    cells = np.where(rng.random((n_genes, n_samples)) < 0.4, "Missense_Mutation", False)
    cells = cells.astype(object)
    cells[0, :3] = ["Nonsense_Mutation", "Frame_Shift_Del", "Splice_Site"]
    table = PivotTable(
        pd.DataFrame(
            cells,
            index=[f"GENE{i}" for i in range(n_genes)],
            columns=[f"S{i:03d}" for i in range(n_samples)],
        )
    )
    metadata = table.sample_metadata
    metadata["subtype"] = np.repeat(["LUAD", "LUSC"], [n_samples // 2] * 2)
    metadata["sex"] = rng.choice(["female", "male"], n_samples)
    metadata["stage"] = [f"stage {i % 7}" for i in range(n_samples)]
    metadata["smoking"] = rng.choice(["never", "former", "current"], n_samples)
    metadata["vital_status"] = rng.choice(["alive", "dead"], n_samples)
    metadata["centre"] = [f"collection centre {i % 18:02d}" for i in range(n_samples)]
    metadata["age"] = np.linspace(40, 80, n_samples)
    metadata["mutations_count"] = np.arange(n_samples)
    table.feature_metadata["freq"] = np.linspace(0.9, 0.1, n_genes)
    return table


def _oncoplot(height, grouped=False, **render_options):
    op = (
        OncoPlot(_table(), figsize=(12, height))
        .main()
        .add_bar("mutations_count")
        .add_freq()
        .add_sample_annotation(CLINICAL)
    )
    if grouped:
        op.group_samples("subtype")
    return op.render(**render_options)


def _matrix_size(op):
    """Width and height of the (first) matrix section in inches."""
    return op.ax_heatmap.get_position().size * op.fig.get_size_inches()


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("ncols", [2, "auto"])
@pytest.mark.parametrize("height", [4, 10])
def test_oncoplot_makes_room_for_columns_without_shrinking_the_matrix(
    height, ncols, grouped
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = _oncoplot(height, grouped)
        op = _oncoplot(height, grouped, legend_ncols=ncols)
    assert len(_column_starts(op.ax_legend)) >= 2
    np.testing.assert_allclose(_matrix_size(op), _matrix_size(plain), rtol=1e-6)
    blocks = _blocks(op.ax_legend)
    _assert_apart(blocks)
    legend_axis, page = op.ax_legend.get_window_extent(), op.fig.bbox
    others = [ax for ax in op.fig.axes if ax is not op.ax_legend]
    others_end = max(ax.get_window_extent().x1 for ax in others)
    for title, _entries, box in blocks:
        assert others_end < box.x0 and box.x1 <= legend_axis.x1 + 1, title
    assert legend_axis.x1 < page.x1


def test_oncoplot_auto_columns_fit_on_a_short_figure(recwarn):
    op = _oncoplot(4, legend_ncols="auto")
    assert not [w for w in recwarn if "Legend" in str(w.message)]
    floor = op.ax_legend.get_window_extent().y0
    assert all(box.y0 >= floor for _title, _entries, box in _blocks(op.ax_legend))


def test_explicit_legend_width_and_figure_are_left_alone():
    op = _oncoplot(10, legend_ncols=2, legend_width=12)
    assert op.fig.get_figwidth() == 12
    assert op.gs.get_width_ratios()[-1] == 12
    _assert_apart(_blocks(op.ax_legend))


def test_columns_that_run_off_a_figure_we_may_not_widen_warn():
    own_figure = plt.figure(figsize=(12, 4))
    with pytest.warns(
        UserWarning, match="right edge.*Leave out legend_width= and fig="
    ):
        op = _oncoplot(4, legend_ncols="auto", fig=own_figure)
    assert own_figure.get_figwidth() == 12
    _assert_apart(_blocks(op.ax_legend))
