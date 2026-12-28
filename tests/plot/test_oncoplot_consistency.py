"""add_bar(label=) with renamed columns, and group_samples(freq_style=) (issue #105)."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Text

from pymaftools import ObservationMask, load_example_maf
from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.ColorManager import ColorManager
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.style import ACCENT
from pymaftools.plot.Track import BarTrack

GROUP_COLUMNS = ["LUAD_freq", "LUSC_freq"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _table(mask=None):
    """3 genes x 8 samples in two groups, without tmb_* columns."""
    cells = np.full((3, 8), False, dtype=object)
    cells[0, [0, 1, 2, 4]] = ["Missense_Mutation", "Nonsense_Mutation", "Missense_Mutation", "Splice_Site"]
    cells[1, [0, 5, 6]] = ["Splice_Site", "Missense_Mutation", "Missense_Mutation"]
    cells[2, [3]] = ["Nonsense_Mutation"]
    table = SmallVariationTable(
        pd.DataFrame(cells, index=["G0", "G1", "G2"], columns=[f"S{i}" for i in range(8)])
    )
    table.sample_metadata["mutations_count"] = (table != False).sum(axis=0).astype(int)  # noqa: E712
    table.sample_metadata["subtype"] = ["LUAD"] * 4 + ["LUSC"] * 4
    if mask is not None:
        table = table.with_scientific_context(observation_mask=ObservationMask(mask))
    return table.add_freq(group_col="subtype")


def _maf_table():
    return load_example_maf("multisample").to_gene_table().add_freq().head(10)


def _op(table, figsize=(14, 6)):
    return OncoPlot(table, figsize=figsize).main()


def _bar(op):
    (bar,) = [t for t in op.tracks if isinstance(t, BarTrack)]
    return bar


def _axes(op, title):
    (ax,) = [ax for ax in op.fig.axes if ax.get_title() == title]
    return ax


def _titles(op):
    return {ax.get_title() for ax in op.fig.axes} - {""}


def _strip_labels(op):
    return {t.get_text() for ax in op.fig.axes for t in ax.get_xticklabels()}


def _bar_lengths(ax, n):
    lengths = np.zeros(n)
    for patch in ax.patches:
        lengths[round(patch.get_y() + patch.get_height() / 2)] += patch.get_width()
    return lengths


def _assert_no_text_overlap(op):
    op.fig.canvas.draw()
    texts = [t for t in op.fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    # Tick labels outside the axis limits exist as artists but are not drawn.
    tick_labels = {
        id(label)
        for ax in op.fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks())
        for label in (tick.label1, tick.label2)
    }
    drawn_ticks = {
        id(tick.label1)
        for ax in op.fig.axes
        if ax.axison
        for axis in (ax.xaxis, ax.yaxis)
        for tick in axis._update_ticks()
    }
    texts = [t for t in texts if id(t) not in tick_labels or id(t) in drawn_ticks]
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts]
    page = op.fig.bbox
    for i, (text, box) in enumerate(boxes):
        assert page.x0 <= box.x0 and box.x1 <= page.x1, f"{text!r} is clipped"
        assert page.y0 <= box.y0 and box.y1 <= page.y1, f"{text!r} is clipped"
        for other, other_box in boxes[i + 1 :]:
            assert not box.overlaps(other_box), f"{text!r} overlaps {other!r}"


# --- add_bar(label=) --------------------------------------------------------- #


def test_label_sets_title_and_legend_but_summary_keeps_column():
    op = _op(_maf_table()).add_bar("mutations_count", label="Nonsynonymous mutations").render()
    assert _bar(op).label == "Nonsynonymous mutations"
    assert _bar(op).frame.shape[1] > 1
    assert "Nonsynonymous mutations" in _titles(op)
    assert op.has_legend("Nonsynonymous mutations")
    assert not op.has_legend("mutations_count")
    (record,) = [t for t in op.summary()["tracks"] if t["type"] == "BarTrack"]
    assert record["column"] == "mutations_count"


def test_label_defaults_to_column():
    assert _bar(_op(_table()).add_bar()).label == "mutations_count"


def test_label_equal_to_main_legend_keeps_both_legends():
    op = _op(_maf_table()).add_bar(label="Mutation").render()
    legends = op.legend_manager.legend_dict
    assert set(legends["Mutation (bar)"]) <= set(ColorManager.FUNCTIONAL_ORDER)
    assert "Missense_Mutation" in legends["Mutation"]


# --- stacking of renamed columns --------------------------------------------- #


@pytest.mark.parametrize("make_table", [_maf_table, _table])
@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64"])
def test_renamed_count_column_is_stacked_like_the_original(make_table, dtype):
    table = make_table()
    counts = table.sample_metadata["mutations_count"]
    table.sample_metadata["nonsyn_mutations"] = counts.astype(dtype)
    original = _bar(_op(table).add_bar("mutations_count"))
    renamed = _bar(_op(table).add_bar("nonsyn_mutations"))
    assert renamed.frame.shape[1] > 1
    pd.testing.assert_frame_equal(renamed.frame, original.frame)
    assert renamed.cmap == original.cmap
    assert renamed.label == renamed.summary_info["column"] == "nonsyn_mutations"


@pytest.mark.parametrize(
    "values",
    [
        np.arange(8) * 1.5,
        [2.0] * 8,
        [0] * 8,
        [np.nan] * 8,
        [True, False] * 4,
        [str(i) for i in range(8)],
        ["high", "low"] * 4,
    ],
    ids=["other", "constant", "zero", "nan", "bool", "digits", "text"],
)
def test_unrelated_column_stays_single_series(values):
    table = _table()
    table.sample_metadata["other"] = values
    op = _op(table)
    if np.array_equal(pd.isna(values), [True] * 8):
        with pytest.warns(UserWarning, match="entirely missing"):
            op.add_bar("other")
    else:
        op.add_bar("other")
    assert _bar(op).frame.shape[1] == 1
    assert _bar(op).cmap is None


def test_text_copy_of_the_counts_is_not_stacked():
    table = _table()
    table.sample_metadata["as_text"] = table.sample_metadata["mutations_count"].astype(str)
    assert _bar(_op(table).add_bar("as_text")).cmap is None


def test_zero_column_is_not_stacked_when_there_are_no_mutations():
    table = _table()
    table.sample_metadata["age_offset"] = 0
    for group in ColorManager.FUNCTIONAL_ORDER:
        table.sample_metadata[f"tmb_{group}"] = 0
    assert _bar(_op(table).add_bar("age_offset")).cmap is None


def test_renamed_column_on_log_scale_or_with_colour_stays_single_series():
    table = _table()
    table.sample_metadata["n_mut"] = table.sample_metadata["mutations_count"]
    for options in ({"scale": "log"}, {"color": "steelblue"}, {"color_by": "none"}):
        assert _bar(_op(table).add_bar("n_mut", **options)).frame.shape[1] == 1


def test_explicit_color_by_on_custom_column():
    table = _maf_table()
    table.sample_metadata["n_mut"] = table.sample_metadata["mutations_count"]
    table.sample_metadata["age"] = np.arange(table.shape[1]) + 50
    bar = _bar(_op(table).add_bar("n_mut", color_by="functional_group"))
    assert set(bar.frame.columns) <= set(ColorManager.FUNCTIONAL_ORDER)
    for color_by in ("functional_group", "class"):
        with pytest.raises(ValueError, match="cannot stack 'age'.*mutations_count"):
            _op(table).add_bar("age", color_by=color_by)

    table = _table()
    table.sample_metadata["n_mut"] = table.sample_metadata["mutations_count"]
    assert "Splice_Site" in _bar(_op(table).add_bar("n_mut", color_by="class")).frame


# --- group_samples(freq_style=) ---------------------------------------------- #


def test_invalid_freq_style_raises():
    with pytest.raises(ValueError, match="'auto', 'heatmap' or 'bar'; got 'bars'"):
        _op(_table()).group_samples("subtype", freq=True, freq_style="bars")


@pytest.mark.parametrize("group_first", [True, False])
@pytest.mark.parametrize(
    ("freq_style", "overall_style", "expected"),
    [
        ("auto", "bar", "bar"),
        ("auto", "heatmap", "heatmap"),
        ("auto", None, "heatmap"),
        ("heatmap", "bar", "heatmap"),
        ("bar", "heatmap", "bar"),
        ("bar", None, "bar"),
    ],
)
def test_freq_style_is_resolved_in_either_call_order(
    group_first, freq_style, overall_style, expected
):
    op = _op(_table())
    calls = [lambda: op.group_samples("subtype", freq=True, freq_style=freq_style)]
    if overall_style:
        calls.append(lambda: op.add_freq(["freq"], style=overall_style))
    for call in calls if group_first else reversed(calls):
        call()
    op.render()
    drawn = _titles(op) if expected == "bar" else _strip_labels(op)
    absent = _strip_labels(op) if expected == "bar" else _titles(op)
    assert set(GROUP_COLUMNS) <= drawn
    assert not set(GROUP_COLUMNS) & absent
    assert op.summary()["sample_group_freq_style"] == expected


def test_group_bars_match_overall_bars():
    table = _table()
    op = (
        _op(table, figsize=(14, 9))
        .add_bar(label="Mutations", show_median=True, size=3)
        .group_samples("subtype", show_n=True, freq=True)
        .add_freq(["freq"], style="bar")
        .render(show_altered_summary=True)
    )
    palette = {to_hex(c) for c in op.tracks[0].cmap_dict.values()}
    axes = {column: _axes(op, column) for column in [*GROUP_COLUMNS, "freq"]}
    for column, ax in axes.items():
        percent = table.feature_metadata[column].to_numpy(dtype=float) * 100
        np.testing.assert_allclose(_bar_lengths(ax, 3), percent)
        assert [t.get_text() for t in ax.texts] == [f"{p:.0f}%" for p in percent]
        assert {to_hex(p.get_facecolor()) for p in ax.patches} <= palette
    assert len({ax.get_xlim() for ax in axes.values()}) == 1
    widths = [ax.get_position().width for ax in axes.values()]
    np.testing.assert_allclose(widths, widths[0])

    assert list(op.legend_manager.legend_dict) == ["Mutation", "subtype"]
    summary = op.summary()
    assert [t["column"] for t in summary["tracks"] if t["side"] == "right"] == ["freq"]
    json.dumps(summary)
    _assert_no_text_overlap(op)


def test_group_bars_use_only_the_samples_of_their_group():
    table = _table()
    suffixed = {c: c.replace("_freq", " rate") for c in GROUP_COLUMNS}
    table.feature_metadata = table.feature_metadata.rename(columns=suffixed)
    op = _op(table).group_samples("subtype", freq=True, freq_style="bar", freq_suffix=" rate")
    luad, lusc = op._group_freq_tracks()
    assert luad.frame.loc["G0", "Missense_Mutation"] == pytest.approx(50)
    assert luad.frame.loc["G0", "Nonsense_Mutation"] == pytest.approx(25)
    assert lusc.frame.loc["G0", "Missense_Mutation"] == 0
    assert lusc.frame.loc["G0", "Splice_Site"] == pytest.approx(25)


def test_group_bars_respect_observation_mask():
    mask = pd.DataFrame(
        True, index=["G0", "G1", "G2"], columns=[f"S{i}" for i in range(8)]
    )
    mask.loc["G0", "S3"] = False
    op = _op(_table(mask)).group_samples("subtype", freq=True, freq_style="bar").render()
    # 3 mutated of 3 observed LUAD samples; the fourth was not assessed.
    assert _bar_lengths(_axes(op, "LUAD_freq"), 3)[0] == pytest.approx(100)


def test_group_bars_take_over_the_options_of_overall_bars():
    op = (
        _op(_table())
        .add_freq(["freq"], style="bar", color="red", vmax=100, size=4)
        .group_samples("subtype", freq=True, freq_annot=False)
        .render()
    )
    for column in GROUP_COLUMNS:
        ax = _axes(op, column)
        assert {to_hex(p.get_facecolor()) for p in ax.patches} == {to_hex("red")}
        assert ax.get_xlim() == (0, 100)
        assert not ax.texts
    assert {t.size for t in op._group_freq_tracks()} == {4}


def test_group_bars_are_single_coloured_for_a_binary_table():
    table = _table()
    binary = table.to_binary_table()
    binary.feature_metadata = table.feature_metadata
    binary.sample_metadata = table.sample_metadata
    op = _op(binary).group_samples("subtype", freq=True, freq_style="bar")
    assert {t.color for t in op._group_freq_tracks()} == {ACCENT}


def test_group_bars_with_feature_sections_and_second_render():
    table = _table()
    table.feature_metadata["pathway"] = ["A", "A", "B"]
    op = (
        _op(table)
        .group_features("pathway")
        .group_samples("subtype", freq=True)
        .add_freq(["freq"], style="bar")
    )
    registered_size = op.tracks[-1].size
    op.render()
    first = _axes(op, "LUAD_freq").get_position().bounds
    limits = {
        ax.get_xlim() for ax in op.fig.axes if any("%" in t.get_text() for t in ax.texts)
    }
    assert len(limits) == 1
    op.render()
    assert _axes(op, "LUAD_freq").get_position().bounds == first
    assert op.tracks[-1].size == registered_size


def test_group_bars_missing_column_raises():
    table = _table()
    table.feature_metadata = table.feature_metadata.drop(columns="LUSC_freq")
    op = _op(table).group_samples("subtype", freq=True, freq_style="bar")
    with pytest.raises(ValueError, match="LUSC_freq.*add_freq"):
        op.render()
