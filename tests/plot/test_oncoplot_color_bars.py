"""Tests for Issue #97: stacked mutation-class bars and default group color bar."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from pymaftools import ObservationMask, PivotTable, load_example_maf
from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.ColorManager import ColorManager
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.Track import BarTrack, CategoricalTrack


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _axes_with_title(op, title):
    (ax,) = [ax for ax in op.fig.axes if ax.get_title() == title]
    return ax


def _handbuilt_table():
    """6 genes x 8 samples with multiple mutation classes and exact mutations_count."""
    cells = np.full((6, 8), False, dtype=object)
    cells[0, :5] = ["Missense_Mutation", "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Splice_Site"]
    cells[1, :4] = ["Missense_Mutation", "Nonsense_Mutation", "Missense_Mutation", "Frame_Shift_Del"]
    cells[2, 2:5] = ["Splice_Site", "Missense_Mutation", "Missense_Mutation"]
    cells[3, [0, 3, 6]] = ["Nonsense_Mutation", "Frame_Shift_Del", "Missense_Mutation"]
    cells[4, [1, 7]] = ["Missense_Mutation", "Missense_Mutation"]
    cells[5, [4]] = ["Frame_Shift_Del"]
    table = SmallVariationTable(
        pd.DataFrame(
            cells,
            index=[f"GENE{i}" for i in range(6)],
            columns=[f"S{i:02d}" for i in range(8)],
        )
    )
    table.sample_metadata["mutations_count"] = table.to_binary_table().sum(axis=0).astype(int)
    table.sample_metadata["subtype"] = ["LUAD"] * 4 + ["LUSC"] * 4
    return table.add_freq(group_col="subtype")


def _maf_table(top=15):
    maf = load_example_maf("multisample")
    return maf.to_gene_table().add_freq().sort_features(by="freq").head(top)


def _stacked_bar_totals_horizontal(ax):
    totals = {}
    for patch in ax.patches:
        y = round(patch.get_y(), 6)
        totals[y] = totals.get(y, 0.0) + patch.get_width()
    return [totals[y] for y in sorted(totals)]


def _stacked_bar_colors(ax):
    return {to_hex(p.get_facecolor()) for p in ax.patches if p.get_width() > 0 or p.get_height() > 0}


# --- 1. Top sample mutation bar (add_bar / default_oncoplot) ---------------- #


def test_add_bar_auto_uses_tmb_functional_groups_when_present():
    table = _maf_table()
    op = table.plot.oncoplot(figsize=(10, 6)).main().add_bar("mutations_count").render()
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))

    # Stacked across non-zero functional groups (without tmb_ prefix)
    assert bar.frame.shape[1] >= 2
    assert not any(c.startswith("tmb_") for c in bar.frame.columns)
    assert set(bar.frame.columns).issubset(ColorManager.FUNCTIONAL_ORDER)
    np.testing.assert_allclose(
        bar.frame.sum(axis=1).to_numpy(dtype=float),
        table.sample_metadata["mutations_count"].to_numpy(dtype=float),
    )
    assert bar.cmap == ColorManager.FUNCTIONAL_CMAP
    # Bar colors match FUNCTIONAL_CMAP
    ax = _axes_with_title(op, "mutations_count")
    expected = {to_hex(ColorManager.FUNCTIONAL_CMAP[c]) for c in bar.frame.columns}
    assert _stacked_bar_colors(ax).issubset(expected)
    assert op.has_legend("mutations_count")
    assert op.has_legend("Mutation")


def test_default_oncoplot_stacks_top_bar():
    table = _maf_table(top=10)
    op = OncoPlot.default_oncoplot(table, figsize=(10, 6))
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))
    assert bar.frame.shape[1] >= 2
    np.testing.assert_allclose(
        bar.frame.sum(axis=1).to_numpy(dtype=float),
        table.sample_metadata["mutations_count"].to_numpy(dtype=float),
    )


def test_add_bar_auto_falls_back_to_matrix_classes_without_tmb_cols():
    table = _handbuilt_table()
    op = table.plot.oncoplot(figsize=(10, 6)).main().add_bar("mutations_count").render()
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))

    assert bar.frame.shape[1] == 4
    np.testing.assert_allclose(
        bar.frame.sum(axis=1).to_numpy(dtype=float),
        table.sample_metadata["mutations_count"].to_numpy(dtype=float),
    )
    # Same palette as main matrix -> no duplicate legend block
    assert list(op.legend_manager.legend_dict) == ["Mutation"]
    assert bar.show_legend is False


def test_add_bar_color_by_class_matches_main_cmap_even_when_added_before_main():
    table = _maf_table(top=8)
    # Call add_bar BEFORE main() to confirm call-order independence
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .add_bar("mutations_count", color_by="class")
        .main()
        .render()
    )
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))
    main_track = op.tracks[1]
    assert bar.cmap == main_track.cmap_dict
    assert list(op.legend_manager.legend_dict) == ["Mutation"]


def test_add_bar_color_by_functional_group_explicit_and_missing_raises():
    table = _maf_table()
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count", color_by="functional_group")
        .render()
    )
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))
    assert set(bar.frame.columns).issubset(ColorManager.FUNCTIONAL_ORDER)

    handbuilt = _handbuilt_table()
    with pytest.raises(ValueError, match="tmb_"):
        handbuilt.plot.oncoplot().main().add_bar(
            "mutations_count", color_by="functional_group"
        )


def test_add_bar_auto_falls_back_to_monochrome_when_sums_mismatch():
    table = _handbuilt_table()
    table.sample_metadata["mutations_count"] = np.arange(1, len(table.columns) + 1) * 10
    op = table.plot.oncoplot(figsize=(10, 6)).main().add_bar("mutations_count").render()
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))
    assert bar.frame.shape[1] == 1
    assert bar.cmap is None


def test_add_bar_none_and_explicit_color_stay_monochrome():
    table = _maf_table()
    op_none = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count", color_by="none")
        .render()
    )
    bar_none = next(t for t in op_none.tracks if isinstance(t, BarTrack))
    assert bar_none.frame.shape[1] == 1
    assert bar_none.cmap is None

    op_color = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count", color="steelblue")
        .render()
    )
    bar_color = next(t for t in op_color.tracks if isinstance(t, BarTrack))
    assert bar_color.frame.shape[1] == 1
    assert bar_color.color == "steelblue"
    assert bar_color.cmap is None


def test_add_bar_log_scale_auto_falls_back_and_explicit_raises():
    table = _maf_table()
    # auto + log must NOT crash; falls back to monochrome single-series
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count", scale="log")
        .render()
    )
    bar = next(t for t in op.tracks if isinstance(t, BarTrack))
    assert bar.frame.shape[1] == 1
    assert bar.scale == "log"
    assert _axes_with_title(op, "mutations_count (log)").get_yscale() == "function"

    for mode in ("class", "functional_group"):
        with pytest.raises(ValueError, match="scale='log'"):
            table.plot.oncoplot().main().add_bar(
                "mutations_count", color_by=mode, scale="log"
            )


def test_add_bar_preserves_summary_info():
    table = _maf_table()
    op = table.plot.oncoplot(figsize=(10, 6)).main().add_bar("mutations_count").render()
    record = next(t for t in op.summary()["tracks"] if t["type"] == "BarTrack")
    assert record["column"] == "mutations_count"
    assert record["source"] == "sample_metadata"
    assert record["n_values"] == table.shape[1]


# --- 2. Right gene frequency bar stacked by mutation class ------------------ #


def test_bartrack_bar_value_labels_stacked_totals_and_skips_all_nan():
    frame = pd.DataFrame(
        {"A": [30.0, np.nan, 10.0], "B": [20.0, np.nan, 5.0]},
        index=["G0", "G1", "G2"],
    )
    with pytest.warns(UserWarning, match="NaN"):
        fig, ax = plt.subplots()
        BarTrack(
            frame,
            "freq",
            side="right",
            cmap={"A": "#C0392B", "B": "#7F7F7F"},
            bar_value=True,
            value_format=lambda v: f"{v:.0f}%",
        ).render(ax)
    assert [t.get_text() for t in ax.texts] == ["50%", "15%"]
    assert [round(t.get_position()[0], 6) for t in ax.texts] == [50.0, 15.0]
    plt.close(fig)


def test_add_freq_bar_stacks_by_class_matching_main_matrix_and_no_dup_legend():
    table = _handbuilt_table()
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_freq(["LUAD_freq", "LUSC_freq", "freq"], style="bar")
        .render()
    )
    main_cmap = op.tracks[0].cmap_dict
    assert list(op.legend_manager.legend_dict) == ["Mutation"]

    for col in ("LUAD_freq", "LUSC_freq", "freq"):
        ax = _axes_with_title(op, col)
        expected_pct = table.feature_metadata[col].to_numpy(dtype=float) * 100
        actual_pct = _stacked_bar_totals_horizontal(ax)
        np.testing.assert_allclose(actual_pct, expected_pct)
        # Percentage labels appear for every gene
        assert [t.get_text() for t in ax.texts] == [
            f"{float(f'{v / 100:.2f}'):.0%}" for v in expected_pct
        ]
        # Colors match the main matrix palette
        main_hex = {to_hex(v) for k, v in main_cmap.items() if k != "False"}
        assert _stacked_bar_colors(ax).issubset(main_hex)

    # Verify group-specific breakdown: GENE0 in LUSC has only Splice_Site (1 of 4 = 25%)
    lusc_track = next(t for t in op.tracks if isinstance(t, BarTrack) and t.label == "LUSC_freq")
    assert lusc_track.frame.loc["GENE0", "Splice_Site"] == pytest.approx(25.0)
    assert lusc_track.frame.loc["GENE0", "Missense_Mutation"] == pytest.approx(0.0)


def test_add_freq_bar_respects_observation_mask():
    df = pd.DataFrame(
        {
            "S0": ["Missense_Mutation", False],
            "S1": ["Nonsense_Mutation", False],
            "S2": [False, False],
            "S3": [False, "Frame_Shift_Del"],  # G0/S3 is unobserved wild-type
        },
        index=["G0", "G1"],
    )
    mask = pd.DataFrame(
        {
            "S0": [True, True],
            "S1": [True, True],
            "S2": [True, True],
            "S3": [False, True],
        },
        index=["G0", "G1"],
    )
    table = (
        SmallVariationTable(df)
        .with_scientific_context(observation_mask=ObservationMask(mask))
        .add_freq()
    )
    op = table.plot.oncoplot(figsize=(8, 4)).main().add_freq(style="bar").render()
    track = next(t for t in op.tracks if isinstance(t, BarTrack))
    # G0: 2 mutated of 3 observed = 66.67% (NOT 2/4 = 50%); split equally by class
    assert table.feature_metadata.loc["G0", "freq"] == pytest.approx(2.0 / 3.0)
    assert track.frame.loc["G0"].sum() == pytest.approx(
        table.feature_metadata.loc["G0", "freq"] * 100
    )
    assert track.frame.loc["G0", "Missense_Mutation"] == pytest.approx(100.0 / 3.0)
    assert track.frame.loc["G0", "Nonsense_Mutation"] == pytest.approx(100.0 / 3.0)
    assert track.frame.loc["G0", "Frame_Shift_Del"] == pytest.approx(0.0)
    # G1: 1 mutated of 4 observed = 25% Frame_Shift_Del
    assert track.frame.loc["G1", "Frame_Shift_Del"] == pytest.approx(25.0)


def test_add_freq_bar_monochrome_with_explicit_color_or_flag():
    table = _handbuilt_table()
    op_color = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_freq(style="bar", color="red")
        .render()
    )
    track_color = next(t for t in op_color.tracks if isinstance(t, BarTrack))
    assert track_color.frame.shape[1] == 1
    assert track_color.color == "red"

    op_flag = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_freq(style="bar", color_by_class=False)
        .render()
    )
    track_flag = next(t for t in op_flag.tracks if isinstance(t, BarTrack))
    assert track_flag.frame.shape[1] == 1
    assert track_flag.cmap is None


def test_add_freq_bar_auto_stays_monochrome_on_numeric_and_boolean_tables():
    num_df = pd.DataFrame(
        np.array([[1.0, 0.0], [0.5, -0.5]]), index=["G0", "G1"], columns=["S0", "S1"]
    )
    num_table = PivotTable(num_df)
    num_table.feature_metadata["freq"] = [0.5, 1.0]
    op_num = num_table.plot.oncoplot().main(kind="cnv").add_freq(style="bar").render()
    track_num = next(t for t in op_num.tracks if isinstance(t, BarTrack))
    assert track_num.frame.shape[1] == 1

    bool_table = _handbuilt_table().to_binary_table().add_freq()
    op_bool = bool_table.plot.oncoplot().main().add_freq(style="bar").render()
    track_bool = next(t for t in op_bool.tracks if isinstance(t, BarTrack))
    assert track_bool.frame.shape[1] == 1

    with pytest.raises(ValueError, match="color_by_class=True"):
        bool_table.plot.oncoplot().main().add_freq(style="bar", color_by_class=True)


# --- 3. Default group color bar on group_samples ---------------------------- #


def test_group_samples_adds_color_bar_and_legend_by_default():
    table = _handbuilt_table()
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count")
        .group_samples("subtype")
        .render()
    )
    assert op.has_legend("subtype")
    group_bar_axes = [
        ax for ax in op.fig.axes if ax.collections and ax.get_ylim()[0] == 1
    ]
    assert len(group_bar_axes) == 2
    assert any(
        t.get_text() == "subtype"
        for ax in group_bar_axes
        for t in ax.get_yticklabels()
    )
    # Placed between top bar and main matrix
    bar_y0 = _axes_with_title(op, "mutations_count").get_position().y0
    strip_y0 = group_bar_axes[0].get_position().y0
    strip_y1 = group_bar_axes[0].get_position().y1
    heat_y1 = op.ax_heatmap.get_position().y1
    assert heat_y1 <= strip_y0
    assert strip_y1 <= bar_y0


def test_group_samples_show_group_bar_false_suppresses_strip():
    table = _handbuilt_table()
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .group_samples("subtype", show_group_bar=False)
        .render()
    )
    assert not op.has_legend("subtype")
    assert len([ax for ax in op.fig.axes if ax.collections]) == 2


def test_group_samples_does_not_duplicate_explicit_sample_annotation():
    table = _handbuilt_table()
    # Both call orders must produce exactly 1 CategoricalTrack strip (2 section axes)
    for add_first in (False, True):
        op = table.plot.oncoplot(figsize=(10, 6)).main()
        if add_first:
            op.add_sample_annotation(["subtype"], side="bottom").group_samples("subtype")
        else:
            op.group_samples("subtype").add_sample_annotation(["subtype"], side="bottom")
        op.render()
        assert len([t for t in op.tracks if isinstance(t, CategoricalTrack)]) == 1
        assert op._last_auto_group_track is None
        strip_axes = [ax for ax in op.fig.axes if ax.collections and ax.get_ylim()[0] == 1]
        assert len(strip_axes) == 2
        assert op.has_legend("subtype")
        plt.close(op.fig)


def test_group_samples_bottom_side_and_custom_cmap():
    table = _handbuilt_table()
    custom = {"LUAD": "#112233", "LUSC": "#445566"}
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .group_samples("subtype", group_bar_side="bottom", group_bar_cmap=custom)
        .render()
    )
    strip_axes = [ax for ax in op.fig.axes if ax.collections and ax.get_ylim()[0] == 1]
    assert len(strip_axes) == 2
    # Positioned below main matrix
    assert strip_axes[0].get_position().y1 <= op.ax_heatmap.get_position().y0
    assert op.legend_manager.legend_dict["subtype"] == custom

    with pytest.raises(ValueError, match="group_bar_side"):
        table.plot.oncoplot().group_samples("subtype", group_bar_side="left")


def test_group_samples_titles_never_overlap_group_bar_or_top_bar():
    table = _handbuilt_table()
    op = (
        table.plot.oncoplot(figsize=(10, 6))
        .main()
        .add_bar("mutations_count")
        .add_freq(style="bar")
        .group_samples("subtype", show_n=True)
        .render()
    )
    op.fig.canvas.draw()
    bold_titles = [
        t
        for ax in op.fig.axes
        for t in ax.texts
        if t.get_fontweight() == "bold" and ax is not op.ax_legend
    ]
    strip_axes = [ax for ax in op.fig.axes if ax.collections and ax.get_ylim()[0] == 1]
    bar_label = _axes_with_title(op, "mutations_count").title
    for title in bold_titles:
        tb = title.get_window_extent()
        assert not tb.overlaps(bar_label.get_window_extent())
        for strip_ax in strip_axes:
            assert not tb.overlaps(strip_ax.get_window_extent())


def test_add_bar_functional_group_dedups_legend_when_matrix_uses_functional_cmap():
    table = _maf_table()
    collapsed = table.collapse_classes()
    op = (
        collapsed.plot.oncoplot(figsize=(10, 6), cmap=ColorManager.FUNCTIONAL_CMAP)
        .main()
        .add_bar("mutations_count")
        .add_freq(style="bar")
        .render()
    )
    assert op.has_legend("Mutation")
    assert not op.has_legend("mutations_count")
    assert not op.has_legend("freq")
