"""Opt-in OncoPlot options: frequency bars and group sizes in titles.

Each option is another way to show numbers the plot already has, so these tests
compare it with the default rendering instead of with hard-coded values.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.Track import BarTrack, FreqTrack


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _cohort(group_sizes, n_genes=6, seed=0):
    """Genes x samples, contiguous by ``cohort``, with ``<cohort>_freq`` columns."""
    rng = np.random.default_rng(seed)
    labels = [name for name, size in group_sizes.items() for _ in range(size)]
    samples = [f"S{i:03d}" for i in range(len(labels))]
    rates = np.linspace(0.9, 0.05, n_genes)[:, None]
    cells = np.full((n_genes, len(labels)), False, dtype=object)
    cells[rng.random(cells.shape) < rates] = "Missense_Mutation"
    genes = [f"GENE{i}" for i in range(n_genes)]
    table = SmallVariationTable(pd.DataFrame(cells, index=genes, columns=samples))
    table.sample_metadata["cohort"] = labels
    table.sample_metadata["mutations_count"] = np.arange(len(labels))
    return table.add_freq(group_col="cohort")


def _axes_with_title(op, title):
    (ax,) = [ax for ax in op.fig.axes if ax.get_title() == title]
    return ax


def _texts(ax):
    return [text.get_text() for text in ax.texts]


# --- add_freq(style="bar") -------------------------------------------------- #

FREQ_COLUMNS = ["LUAD_freq", "LUSC_freq", "freq"]


def test_bar_labels_equal_the_heat_strip_values():
    table = _cohort({"LUAD": 7, "LUSC": 11})
    # A tie: ".2f" prints 0.465 as 0.47, plain rounding of 46.5 gives 46.
    table.feature_metadata.loc["GENE0", "freq"] = 0.465
    strip = table.plot.oncoplot(figsize=(10, 5)).main().add_freq(FREQ_COLUMNS).render()
    bars = (
        table.plot.oncoplot(figsize=(10, 5))
        .main()
        .add_freq(FREQ_COLUMNS, style="bar")
        .render()
    )
    (strip_ax,) = [
        ax
        for ax in strip.fig.axes
        if [t.get_text() for t in ax.get_xticklabels()] == FREQ_COLUMNS
    ]
    strip_values = np.array(_texts(strip_ax), dtype=float).reshape(len(table), -1)
    for position, column in enumerate(FREQ_COLUMNS):
        ax = _axes_with_title(bars, column)
        assert _texts(ax) == [f"{value:.0%}" for value in strip_values[:, position]]
        np.testing.assert_allclose(
            [bar.get_width() for bar in ax.patches],
            table.feature_metadata[column] * 100,
        )
    assert _texts(_axes_with_title(bars, "freq"))[0] == "47%"


def test_frequency_bars_share_one_scale_and_never_warn_about_it(recwarn):
    table = _cohort({"LUAD": 7, "LUSC": 11})
    op = table.plot.oncoplot().main().add_freq(FREQ_COLUMNS, style="bar").render()
    limits = {_axes_with_title(op, column).get_xlim() for column in FREQ_COLUMNS}
    assert len(limits) == 1
    assert not [w for w in recwarn if "scale" in str(w.message)]


def test_default_style_is_still_one_heat_strip():
    table = _cohort({"LUAD": 7, "LUSC": 11})
    op = table.plot.oncoplot().main().add_freq(FREQ_COLUMNS)
    (track,) = [track for track in op.tracks if track.side == "right"]
    assert isinstance(track, FreqTrack)
    assert list(track.freq_data.columns) == FREQ_COLUMNS


@pytest.mark.parametrize("figsize", [(8, 5), (14, 7), (20, 15)])
@pytest.mark.parametrize("side", ["right", "left"])
def test_frequency_bar_labels_stay_clear_of_bars_and_neighbours(side, figsize):
    """The track is sized for the paper width, so labels never run into the
    next column, and they are written past the bar's end on both sides."""
    table = _cohort({"LUAD": 7, "LUSC": 11})
    op = (
        table.plot.oncoplot(figsize=figsize)
        .main()
        .add_freq(FREQ_COLUMNS, side=side, style="bar")
        .render()
    )
    op.fig.canvas.draw()
    for column in FREQ_COLUMNS:
        ax = _axes_with_title(op, column)
        track_box = ax.get_window_extent()
        for bar, label in zip(ax.patches, ax.texts):
            bar_box, label_box = bar.get_window_extent(), label.get_window_extent()
            assert track_box.x0 - 1 <= label_box.x0 and label_box.x1 <= track_box.x1 + 1
            if side == "right":
                assert label_box.x0 >= bar_box.x1 - 1
            else:
                assert label_box.x1 <= bar_box.x0 + 1
        title_box = ax.title.get_window_extent()
        assert title_box.width <= track_box.width


def test_bar_track_options_can_be_overridden():
    table = _cohort({"LUAD": 7})
    op = table.plot.oncoplot().main()
    op.add_freq(style="bar", color="red", size=4, vmax=100)
    track = op.tracks[-1]
    assert isinstance(track, BarTrack)
    assert (track.color, track.size, track._axis_max()) == ("red", 4, 100)


def test_frequency_bars_reject_missing_columns_and_unknown_styles():
    table = _cohort({"LUAD": 7})
    op = table.plot.oncoplot().main()
    with pytest.raises(ValueError, match=r"ASC_freq.*table\.add_freq\(\)"):
        op.add_freq(["ASC_freq"], style="bar")
    with pytest.raises(ValueError, match="'heatmap' or 'bar'.*'bars'"):
        op.add_freq(style="bars")


def test_frequency_bars_are_listed_in_the_summary():
    table = _cohort({"LUAD": 7})
    op = table.plot.oncoplot().main().add_freq(style="bar").render()
    record = op.summary()["tracks"][-1]
    assert (record["type"], record["column"]) == ("BarTrack", "freq")
