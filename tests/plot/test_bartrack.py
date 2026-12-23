"""Intent tests for the generalized BarTrack (two-axis, stackable, directional).

These encode WHY the generalization matters: a maftools-style oncoplot must be
able to attach a mutation-type-stacked bar (or any bar) on ANY of the four
sides, growing away from or toward the matrix, and stay aligned/scaled when the
matrix is split into grouped sections.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from pymaftools.core.PivotTable import PivotTable
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.Track import BarTrack


def _stacked_frame(n=4):
    # rows = positions (samples/features), cols = stack categories
    return pd.DataFrame(
        {"A": np.arange(1, n + 1), "B": np.arange(n, 0, -1)},
        index=[f"P{i}" for i in range(n)],
    )


CMAP = {"A": "#C0392B", "B": "#7F7F7F"}


def _render(track):
    fig, ax = plt.subplots()
    track.render(ax)
    return fig, ax


def test_vertical_sides_use_position_x_axis():
    """top/bottom are sample-aligned: bars run along x with x pinned to columns."""
    for side in ("top", "bottom"):
        fig, ax = _render(BarTrack(_stacked_frame(), side=side, cmap=CMAP))
        # position axis = x, aligned to 4 columns via the half-cell trick
        assert ax.get_xlim() == (-0.5, 3.5)
        plt.close(fig)


def test_horizontal_sides_use_position_y_axis_inverted():
    """left/right are feature-aligned: bars run along y, inverted to row order."""
    for side in ("left", "right"):
        fig, ax = _render(BarTrack(_stacked_frame(), side=side, cmap=CMAP))
        # position axis = y, inverted so row 0 sits on top (matches heatmap)
        lo, hi = ax.get_ylim()
        assert lo > hi  # inverted
        plt.close(fig)


def test_grow_out_vs_in_flips_value_axis_direction():
    """`grow` controls bar direction: out = away from matrix, in = toward it."""
    # top: value axis = y. out -> grows up (normal), in -> inverted (down).
    _, ax_out = _render(BarTrack(_stacked_frame(), side="top", cmap=CMAP, grow="out"))
    _, ax_in = _render(BarTrack(_stacked_frame(), side="top", cmap=CMAP, grow="in"))
    assert ax_out.get_ylim()[0] < ax_out.get_ylim()[1]  # up
    assert ax_in.get_ylim()[0] > ax_in.get_ylim()[1]  # down (toward matrix)

    # right: value axis = x. out -> grows right (normal), in -> inverted (left).
    _, rx_out = _render(BarTrack(_stacked_frame(), side="right", cmap=CMAP, grow="out"))
    _, rx_in = _render(BarTrack(_stacked_frame(), side="right", cmap=CMAP, grow="in"))
    assert rx_out.get_xlim()[0] < rx_out.get_xlim()[1]  # right
    assert rx_in.get_xlim()[0] > rx_in.get_xlim()[1]  # left (toward matrix)

    # left default (out) mirrors right: grows left (inverted x)
    _, lx_out = _render(BarTrack(_stacked_frame(), side="left", cmap=CMAP, grow="out"))
    assert lx_out.get_xlim()[0] > lx_out.get_xlim()[1]
    plt.close("all")


def test_stacked_draws_one_patch_per_category_per_position():
    """A stacked bar must draw every category segment, not collapse to a total."""
    frame = _stacked_frame(n=4)
    fig, ax = _render(BarTrack(frame, side="top", cmap=CMAP))
    # 4 positions x 2 categories = 8 bar patches
    assert len(ax.patches) == frame.shape[0] * frame.shape[1]
    plt.close(fig)


def test_stacked_contributes_legend_single_series_does_not():
    """Legend only makes sense for the coloured (cmap) stack form."""
    stacked = BarTrack(_stacked_frame(), side="top", label="TMB", cmap=CMAP)
    entries = stacked.legend_entries()
    assert entries == {"TMB": CMAP}

    single = BarTrack(np.array([1, 2, 3, 4]), side="top", label="total")
    assert single.legend_entries() is None


def test_nan_values_do_not_collapse_scale_or_poison_stacked_offsets():
    """Missing segments render as zero-height bars with a UserWarning while
    valid totals still determine the shared value scale."""
    frame = pd.DataFrame(
        {"A": [5.0, np.nan, 2.0], "B": [1.0, 3.0, np.nan]},
        index=["P0", "P1", "P2"],
    )

    with pytest.warns(UserWarning, match=r"2 NaN value\(s\).*P1:A.*height 0"):
        fig, ax = _render(BarTrack(frame, side="top", cmap=CMAP))

    assert ax.get_ylim() == pytest.approx((0.0, 6.0))
    heights = np.array([patch.get_height() for patch in ax.patches])
    assert np.isfinite(heights).all()
    np.testing.assert_allclose(heights, [5.0, 0.0, 2.0, 1.0, 3.0, 0.0])
    plt.close(fig)


def test_bar_edges_are_disabled_above_sample_label_density_limit():
    """White outlines remain useful for small cohorts but cannot paint over
    bars once there are more than 50 positions."""
    small_fig, small_ax = _render(BarTrack(np.ones(50), side="top"))
    dense_fig, dense_ax = _render(BarTrack(np.ones(51), side="top"))

    assert small_ax.patches[0].get_edgecolor() == pytest.approx((1, 1, 1, 1))
    assert dense_ax.patches[0].get_edgecolor()[-1] == 0
    assert dense_ax.patches[0].get_linewidth() == 0
    plt.close(small_fig)
    plt.close(dense_fig)


def test_subset_slices_the_side_aligned_axis():
    """top/bottom subset by sample positions; left/right by feature positions.

    This is the bug the rewrite fixes: the old BarTrack ignored `feat`, so a
    feature-aligned bar would not slice with the matrix under grouped rendering.
    """
    top = BarTrack(_stacked_frame(n=4), side="top", cmap=CMAP)
    assert top.subset(samp=[0, 1]).frame.shape[0] == 2
    assert top.subset(feat=[0]).frame.shape[0] == 4  # feat ignored for top

    left = BarTrack(_stacked_frame(n=4), side="left", cmap=CMAP)
    assert left.subset(feat=[0, 1, 2]).frame.shape[0] == 3
    assert left.subset(samp=[0]).frame.shape[0] == 4  # samp ignored for left


def test_backward_compatible_single_value_top_bar():
    """The legacy BarTrack(values_1d, label) call still draws a vertical top bar."""
    track = BarTrack(np.array([5, 3, 8]), "TMB")
    assert track.side == "top"
    fig, ax = _render(track)
    assert ax.get_xlim() == (-0.5, 2.5)  # 3 positions, vertical
    assert len(ax.patches) == 3  # single series -> 3 bars
    np.testing.assert_array_equal(track.values, [5, 3, 8])
    plt.close(fig)


def test_invalid_grow_raises():
    """grow must be 'out' or 'in' — fail loud on a typo."""
    with pytest.raises(ValueError, match="grow"):
        BarTrack(_stacked_frame(), side="top", grow="up")


# --- value scale and labels inside an OncoPlot ----------------------------- #

ALL_SIDES = ("top", "bottom", "left", "right")


def _grouped_table():
    """6 genes in 3 groups x 8 samples in 2 groups, contiguous by group."""
    genes = [f"G{i}" for i in range(6)]
    samples = [f"S{i}" for i in range(8)]
    cells = np.full((6, 8), False, dtype=object)
    cells[::2, ::3] = "Missense_Mutation"
    table = PivotTable(pd.DataFrame(cells, index=genes, columns=samples))
    table.feature_metadata["pathway"] = ["A", "A", "B", "B", "C", "C"]
    table.sample_metadata["cohort"] = ["X"] * 3 + ["Y"] * 5
    return table


def _bar(side, peak, label, color, **kwargs):
    """A bar track aligned to ``side`` whose values climb to ``peak``; the peak
    sits in the last section only, so per-section scaling would be caught."""
    n = 8 if side in ("top", "bottom") else 6
    values = np.linspace(peak / n, peak, n)
    return BarTrack(values, label, side=side, color=color, **kwargs)


def _oncoplot(*tracks, group=False):
    op = OncoPlot(_grouped_table(), figsize=(10, 6)).main()
    for track in tracks:
        op.add_track(track)
    if group:
        op.group_features(by="pathway").group_samples(by="cohort")
    return op.render()


def _bar_axes(op, color):
    """Axes of one track (identified by its bar colour), in drawing order:
    top-to-bottom sections for left/right, left-to-right for top/bottom."""
    axes = [
        ax
        for ax in op.fig.axes
        if any(p.get_facecolor() == to_rgba(color) for p in ax.patches)
    ]
    return sorted(axes, key=lambda a: (-a.get_position().y0, a.get_position().x0))


def _inches_per_unit(op, ax, side):
    """Drawn bar length (inches) divided by the bar's value, checked to be the
    same for every bar in the axes."""
    horizontal = side in ("left", "right")
    ratios = []
    for patch in ax.patches:
        box = patch.get_window_extent()
        drawn = box.width if horizontal else box.height
        value = patch.get_width() if horizontal else patch.get_height()
        ratios.append(drawn / op.fig.dpi / value)
    np.testing.assert_allclose(ratios, ratios[0])
    return ratios[0]


def _value_ticks(ax, side):
    axis = ax.xaxis if side in ("left", "right") else ax.yaxis
    return [t for t in axis.get_ticklabels() if t.get_text()]


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("side", ALL_SIDES)
def test_same_unit_bars_draw_equal_values_at_equal_length(side, group):
    """LUAD % next to LUSC %: a longer bar must mean a larger percentage."""
    op = _oncoplot(
        _bar(side, 80, "LUAD %", "red", unit="%"),
        _bar(side, 20, "LUSC %", "blue", unit="%"),
        group=group,
    )
    ratios = [
        _inches_per_unit(op, ax, side)
        for color in ("red", "blue")
        for ax in _bar_axes(op, color)
    ]
    np.testing.assert_allclose(ratios, ratios[0])


@pytest.mark.parametrize("sides", [("left", "right"), ("top", "bottom")])
def test_same_unit_is_shared_across_the_matrix(sides):
    """A mirrored pair around the matrix is compared like an adjacent pair."""
    op = _oncoplot(
        _bar(sides[0], 80, "LUAD %", "red", unit="%"),
        _bar(sides[1], 20, "LUSC %", "blue", unit="%"),
    )
    (red,), (blue,) = _bar_axes(op, "red"), _bar_axes(op, "blue")
    assert _inches_per_unit(op, red, sides[0]) == pytest.approx(
        _inches_per_unit(op, blue, sides[1])
    )


def test_same_unit_is_not_shared_between_sample_and_feature_bars():
    """Per-sample and per-gene bars are never read against each other."""
    op = _oncoplot(
        _bar("top", 80, "sample %", "red", unit="%"),
        _bar("right", 20, "gene %", "blue", unit="%"),
    )
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 20))


def test_different_units_keep_their_own_scale_without_warning(recwarn):
    """Sharing one scale would flatten the % bars next to counts in the 1000s."""
    op = _oncoplot(
        _bar("right", 4000, "Mutations", "red", unit="mutations"),
        _bar("right", 20, "freq %", "blue", unit="%"),
    )
    assert _bar_axes(op, "red")[0].get_xlim() == pytest.approx((0, 4000))
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 20))
    assert not [w for w in recwarn if "scale" in str(w.message)]


@pytest.mark.parametrize("units", [(None, None), ("%", None)])
def test_adjacent_bars_without_unit_warn_and_keep_their_scale(units):
    """Undeclared units cannot be compared safely: say so, change nothing."""
    with pytest.warns(UserWarning, match=r"LUAD.*80.*LUSC.*20.*unit="):
        op = _oncoplot(
            _bar("right", 80, "LUAD", "red", unit=units[0]),
            _bar("right", 20, "LUSC", "blue", unit=units[1]),
        )
    assert _bar_axes(op, "red")[0].get_xlim() == pytest.approx((0, 80))
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 20))


def test_single_bar_per_side_does_not_warn(recwarn):
    _oncoplot(_bar("top", 80, "a", "red"), _bar("right", 20, "b", "blue"))
    assert not [w for w in recwarn if "scale" in str(w.message)]


def test_vmax_sets_the_axis_and_extends_to_the_shared_unit():
    op = _oncoplot(
        _bar("right", 80, "LUAD %", "red", unit="%", vmax=100),
        _bar("right", 20, "LUSC %", "blue", unit="%"),
    )
    assert _bar_axes(op, "red")[0].get_xlim() == pytest.approx((0, 100))
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 100))

    fig, ax = _render(BarTrack([1, 2, 3], vmax=10))
    assert ax.get_ylim() == pytest.approx((0, 10))
    plt.close(fig)


@pytest.mark.parametrize("vmax", [50, 0, np.nan])
def test_vmax_that_would_cut_bars_raises(vmax):
    with pytest.raises(ValueError, match="vmax.*80"):
        BarTrack([10, 80], "LUAD %", vmax=vmax)


def test_rerender_recomputes_the_shared_scale():
    """A scale pinned by an earlier render must not leak into the next one."""
    op = _oncoplot(_bar("right", 20, "LUSC %", "blue", unit="%"))
    op.add_track(_bar("right", 80, "LUAD %", "red", unit="%")).render()
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 80))
    op.tracks.pop()
    op.render()
    assert _bar_axes(op, "blue")[0].get_xlim() == pytest.approx((0, 20))


@pytest.mark.parametrize("side", ALL_SIDES)
def test_grouped_bar_shows_label_ticks_and_axis_line_once(side):
    """Sections of one track share a scale, so one title and one value axis."""
    op = _oncoplot(_bar(side, 80, "LUAD %", "red"), group=True)
    axes = _bar_axes(op, "red")
    horizontal = side in ("left", "right")
    assert len(axes) == (3 if horizontal else 2)

    limits = [sorted(ax.get_xlim() if horizontal else ax.get_ylim()) for ax in axes]
    np.testing.assert_allclose(limits, [[0, 80]] * len(axes))

    # title on the first section; value axis on the outer edge of the stack
    # (bottom section for rows, leftmost section for columns).
    titled = ["LUAD %" in (ax.get_title(), ax.get_xlabel()) for ax in axes]
    assert titled == [True] + [False] * (len(axes) - 1)
    ticked = [bool(_value_ticks(ax, side)) for ax in axes]
    spine = "bottom" if horizontal else "left"
    lined = [ax.spines[spine].get_visible() for ax in axes]
    expected = [False] * len(axes)
    expected[-1 if horizontal else 0] = True
    assert ticked == expected
    assert lined == expected


# --- scale="log" ----------------------------------------------------------- #


def _tick_values(ax, side):
    """Labelled value-axis ticks as ``{label: drawn position in pixels}``."""
    horizontal = side in ("left", "right")
    axis = ax.xaxis if horizontal else ax.yaxis
    points = {
        t.get_text(): p for t, p in zip(axis.get_ticklabels(), axis.get_ticklocs())
    }
    to_pixels = ax.transData.transform
    return {
        label: to_pixels((loc, 0) if horizontal else (0, loc))[0 if horizontal else 1]
        for label, loc in points.items()
    }


@pytest.mark.parametrize("side", ALL_SIDES)
def test_log_ticks_are_powers_of_ten_in_original_units(side):
    fig, ax = _render(BarTrack([0, 1, 40, 3650], "TMB", side=side, scale="log"))
    ticks = _tick_values(ax, side)
    assert set(ticks) == {"0", "1", "10", "100", "1000"}
    # Equal ratios are (nearly) equal steps: the axis really is logarithmic.
    steps = abs(ticks["1000"] - ticks["100"]), abs(ticks["100"] - ticks["10"])
    assert steps[0] == pytest.approx(steps[1], rel=0.05)
    assert "TMB (log)" in (ax.get_title(), ax.get_xlabel())
    plt.close(fig)


def test_zero_sits_on_the_labelled_baseline_and_one_is_above_it():
    """On a plain log axis 0 has no position and 1 has no height."""
    fig, ax = _render(BarTrack([0, 1, 1000], "TMB", scale="log"))
    fig.canvas.draw()
    zero, one, largest = [bar.get_window_extent() for bar in ax.patches]
    baseline = _tick_values(ax, "top")["0"]
    assert zero.y0 == zero.y1 == pytest.approx(baseline)
    assert one.height / largest.height == pytest.approx(np.log1p(1) / np.log1p(1000))
    assert one.height > 5
    plt.close(fig)


@pytest.mark.parametrize("largest", [0.6, 5, 9.9, 50, 1000, 2_000_000])
def test_log_ticks_never_overprint_and_always_include_zero(largest):
    for side, figsize in (("top", (6, 0.5)), ("right", (1, 6))):
        fig, ax = plt.subplots(figsize=figsize)
        BarTrack([0, largest], side=side, scale="log").render(ax)
        fig.canvas.draw()
        axis = ax.xaxis if side == "right" else ax.yaxis
        labels = axis.get_ticklabels()
        assert labels[0].get_text() == "0"
        assert len(labels) > 1
        boxes = [label.get_window_extent() for label in labels]
        assert not any(a.overlaps(b) for a, b in zip(boxes, boxes[1:]))
        plt.close(fig)


def test_all_zero_log_bars_still_draw_an_axis():
    fig, ax = _render(BarTrack([0, 0, 0], scale="log"))
    assert "0" in _tick_values(ax, "top")
    assert ax.get_ylim() == pytest.approx((0, 1))
    plt.close(fig)


@pytest.mark.parametrize("side", ALL_SIDES)
def test_log_scale_is_shared_across_groups_and_same_unit_tracks(side):
    op = _oncoplot(
        _bar(side, 3000, "TMB A", "red", unit="mutations", scale="log"),
        _bar(side, 40, "TMB B", "blue", unit="mutations", scale="log"),
        group=True,
    )
    horizontal = side in ("left", "right")
    lengths_per_log_unit = []
    for color in ("red", "blue"):
        for ax in _bar_axes(op, color):
            limits = sorted(ax.get_xlim() if horizontal else ax.get_ylim())
            assert limits == pytest.approx([0, 3000])
            for bar in ax.patches:
                box = bar.get_window_extent()
                drawn = box.width if horizontal else box.height
                value = bar.get_width() if horizontal else bar.get_height()
                lengths_per_log_unit.append(drawn / np.log1p(value))
    np.testing.assert_allclose(lengths_per_log_unit, lengths_per_log_unit[0])


def test_add_bar_exposes_the_log_scale_and_vmax():
    table = _grouped_table()
    table.sample_metadata["TMB"] = [0, 0.5, 1, 2, 4, 8, 16, 300]
    op = table.plot.oncoplot().main().add_bar("TMB", scale="log", vmax=1000)
    op.group_samples(by="cohort").render()
    axes = [ax for ax in op.fig.axes if ax.get_ylim() == pytest.approx((0, 1000))]
    assert len(axes) == 2
    assert axes[0].get_title() == "TMB (log)"
    assert _value_ticks(axes[0], "top") and not _value_ticks(axes[1], "top")


def test_default_scale_is_linear():
    fig, ax = _render(BarTrack([0, 5, 1000], "TMB"))
    assert ax.get_yscale() == "linear"
    assert ax.get_title() == "TMB"
    plt.close(fig)


def test_log_scale_rejects_data_it_would_misrepresent():
    with pytest.raises(ValueError, match=r"'d' has 2 negative.*lowest -3.*'linear'"):
        BarTrack([-3, -1, 0, 4], "d", scale="log")
    with pytest.raises(ValueError, match=r"stacks 2 series.*sum\(axis=1\)"):
        BarTrack(_stacked_frame(), "TMB", cmap=CMAP, scale="log")
    with pytest.raises(ValueError, match="'linear' or 'log'.*'log10'"):
        BarTrack([1, 2], scale="log10")


def test_one_unit_cannot_mix_linear_and_log_axes():
    """A shared unit promises that equal lengths mean equal values."""
    with pytest.raises(ValueError, match=r"'a', 'b'.*unit='n'.*same scale="):
        _oncoplot(
            _bar("top", 80, "a", "red", unit="n", scale="log"),
            _bar("bottom", 80, "b", "blue", unit="n"),
        )


def test_dense_log_bars_leave_no_gaps_that_look_like_zeros():
    """Tall neighbouring bars must touch: a white pixel between them reads as a
    sample with no mutations. Default linear bars keep their width."""
    values = np.full(300, 500.0)
    widths = {
        scale: BarTrack(values, scale=scale).render(plt.subplots()[1]).patches[0]
        for scale in ("linear", "log")
    }
    assert widths["linear"].get_width() == pytest.approx(0.95)
    assert widths["log"].get_width() == pytest.approx(1.0)
    plt.close("all")
