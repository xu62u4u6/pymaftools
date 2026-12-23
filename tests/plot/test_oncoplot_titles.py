"""Titles in an oncoplot must not cover each other or leave the page (issue #94).

Every check compares bounding boxes of the drawn text, because a misplaced title
raises no error: the figure is simply unreadable at that spot.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools.core.PivotTable import PivotTable
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.Track import BarTrack


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _table(sample_groups, feature_groups=None):
    """Mostly empty matrix, contiguous by ``cohort`` (samples) / ``family`` (genes)."""
    feature_groups = feature_groups or {"family": 8}
    cohorts = [name for name, size in sample_groups.items() for _ in range(size)]
    families = [name for name, size in feature_groups.items() for _ in range(size)]
    cells = np.full((len(families), len(cohorts)), False, dtype=object)
    cells[:, ::3] = "Missense_Mutation"
    table = PivotTable(
        pd.DataFrame(
            cells,
            index=[f"GENE{i}" for i in range(len(families))],
            columns=[f"SAMPLE-{i:04d}" for i in range(len(cohorts))],
        )
    )
    table.sample_metadata["cohort"] = cohorts
    table.sample_metadata["sex"] = "female"
    table.sample_metadata["mutations_count"] = np.arange(1, len(cohorts) + 1)
    table.feature_metadata["family"] = families
    table.feature_metadata["freq"] = 0.5
    return table


def _oncoplot(table, figsize=(13, 6.5)):
    return OncoPlot(table, figsize=figsize).main()


def _box(text):
    return text.get_window_extent()


def _group_titles(op):
    return [
        text
        for ax in op.fig.axes
        for text in ax.texts
        if text.get_fontweight() == "bold" and ax is not op.ax_legend
    ]


def _bar_label(op, label="mutations_count"):
    (artist,) = [
        artist
        for ax in op.fig.axes
        for artist in (ax.title, ax.xaxis.label)
        if artist.get_text() == label
    ]
    return artist


def _sample_names(op):
    return [text for ax in op._sample_gutter_axes for text in ax.texts]


def _assert_clear(text, others):
    box = _box(text)
    for other in others:
        assert not box.overlaps(_box(other)), (text.get_text(), other.get_text())


def _assert_mutually_clear(texts):
    for index, text in enumerate(texts):
        _assert_clear(text, texts[index + 1 :])


def _assert_on_page(op, texts):
    page = op.fig.bbox
    for text in texts:
        box = _box(text)
        assert page.x0 <= box.x0 and box.x1 <= page.x1, text.get_text()
        assert page.y0 <= box.y0 and box.y1 <= page.y1, text.get_text()


def _letters(text):
    return "".join(text.split())


# --- bar labels ------------------------------------------------------------- #


@pytest.mark.parametrize("title_align", ["start", "center", "end"])
@pytest.mark.parametrize("group_sizes", [(1, 5), (3, 47), (10, 290), (25, 25)])
def test_top_bar_label_and_group_names_are_clear_of_each_other(
    group_sizes, title_align
):
    table = _table(dict(zip(["pilot", "main cohort"], group_sizes)))
    op = _oncoplot(table).add_bar("mutations_count")
    op.group_samples("cohort", title_align=title_align).render()
    op.fig.canvas.draw()
    titles = _group_titles(op)
    assert [t.get_text() for t in titles] == ["pilot", "main cohort"]
    _assert_mutually_clear([*titles, _bar_label(op)])


@pytest.mark.parametrize("strips", [[], ["sex"]])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("n_samples", [6, 50])
def test_bottom_bar_label_is_clear_of_sample_names_and_strips(
    n_samples, grouped, strips
):
    op = _oncoplot(_table({"A": n_samples // 2, "B": n_samples - n_samples // 2}))
    op.add_bar("mutations_count", side="bottom")
    if strips:
        op.add_sample_annotation(strips)
    if grouped:
        op.group_samples("cohort")
    op.render()
    op.fig.canvas.draw()
    label = _bar_label(op)
    assert len(_sample_names(op)) == n_samples
    _assert_clear(label, _sample_names(op))
    others = [ax for ax in op.fig.axes if ax is not label.axes and ax.axison]
    for ax in others:
        assert not _box(label).overlaps(ax.get_window_extent())


@pytest.mark.parametrize("grouped", [False, True])
def test_inner_top_bar_label_is_clear_of_the_outer_bar(grouped):
    table = _table({"A": 20, "B": 20})
    op = _oncoplot(table).add_bar("mutations_count", unit="mutations")
    op.add_track(BarTrack(np.arange(40), "age", side="top", unit="years"))
    if grouped:
        op.group_samples("cohort")
    op.render()
    op.fig.canvas.draw()
    outer, inner = _bar_label(op), _bar_label(op, "age")
    assert not _box(inner).overlaps(outer.axes.get_window_extent())


def test_a_bar_label_with_nothing_beside_it_takes_no_extra_room():
    """Only the matrix and the tracks have rows, as before."""
    table = _table({"A": 60, "B": 60})
    op = _oncoplot(table).add_bar("mutations_count")
    op.add_track(BarTrack(np.arange(120), "age", side="bottom")).render()
    assert op.gs.get_height_ratios() == [1.0, 20, 1.0]


# --- long group names ------------------------------------------------------- #

LONG_COHORTS = [
    "Lung adenocarcinoma, treatment-naive primary tumours",
    "Lung squamous cell carcinoma, treatment-naive primary tumours",
]
LONG_FAMILIES = {
    "Genome maintenance": 2,
    "Cell adhesion and migration": 2,
    "Extracellular matrix": 5,
    "Ion channel": 9,
}


@pytest.mark.parametrize("title_align", ["start", "center", "end"])
@pytest.mark.parametrize("figsize", [(13, 6.5), (7, 4)])
@pytest.mark.parametrize("group_sizes", [(1, 5), (3, 47), (25, 25), (290, 10)])
def test_long_group_names_stay_whole_readable_and_on_the_page(
    group_sizes, figsize, title_align
):
    table = _table(dict(zip(LONG_COHORTS, group_sizes)), LONG_FAMILIES)
    op = _oncoplot(table, figsize).add_bar("mutations_count")
    op.add_track(BarTrack(np.arange(18), "genes", side="right", size=2))
    op.group_samples("cohort", title_align=title_align)
    op.group_features("family", title_align=title_align).render()
    op.fig.canvas.draw()

    titles = _group_titles(op)
    assert sorted(_letters(t.get_text()) for t in titles) == sorted(
        _letters(name) for name in [*LONG_COHORTS, *LONG_FAMILIES]
    )
    assert {t.get_fontsize() for t in titles} == {11}
    gene_names = [
        text
        for ax in op.fig.axes
        for text in ax.texts
        if text.get_text().startswith("GENE")
    ]
    assert len(gene_names) == 18
    for dpi in (op.fig.dpi, 130):  # text gets wider or narrower with hinting
        op.fig.set_dpi(dpi)
        op.fig.canvas.draw()
        _assert_mutually_clear([*titles, _bar_label(op), _bar_label(op, "genes")])
        for title in titles:
            _assert_clear(title, gene_names)
        _assert_on_page(op, titles)


@pytest.mark.parametrize("n_samples", [50, 300])
def test_many_narrow_groups_keep_their_names_apart(n_samples):
    size = n_samples // 10
    table = _table({f"collection centre {i}": size for i in range(10)})
    op = _oncoplot(table).add_bar("mutations_count").group_samples("cohort").render()
    op.fig.canvas.draw()
    _assert_mutually_clear([*_group_titles(op), _bar_label(op)])
    _assert_on_page(op, _group_titles(op))


def test_group_names_that_fit_change_nothing():
    table = _table({"LUAD": 60, "LUSC": 60}, {"MUC": 9, "ZNF": 9})
    op = _oncoplot(table).add_bar("mutations_count")
    op.group_samples("cohort").group_features("family").render()
    assert op.gs.get_height_ratios()[:2] == [1.0, 1.0]
    assert [t.get_text() for t in _group_titles(op)] == ["LUAD", "LUSC", "MUC", "ZNF"]
    for title in _group_titles(op)[:2]:
        assert _box(title).y0 == pytest.approx(title.axes.bbox.y0, abs=1)


# --- figure title ----------------------------------------------------------- #

FIGURE_TITLE = (
    "Somatic mutation landscape of lung adenocarcinoma and lung squamous cell "
    "carcinoma: recurrently mutated genes, mutation burden and clinical "
    "annotations of the primary tumours in both cohorts"
)


@pytest.mark.parametrize("grouped", [False, True])
def test_long_figure_title_wraps_inside_the_figure(grouped, tmp_path):
    op = _oncoplot(_table({"pilot": 3, "main cohort": 47})).add_bar("mutations_count")
    if grouped:
        op.group_samples("cohort", show_n=True)
    op.render()
    title = op.fig.suptitle(FIGURE_TITLE)
    op.fig.canvas.draw()
    _assert_on_page(op, [title])
    _assert_clear(title, [*_group_titles(op), _bar_label(op)])

    # save() crops to the drawn text, so a title past the edge widens the file.
    op.save(tmp_path / "figure.png", dpi=50, pad_inches=0)
    saved_width = plt.imread(tmp_path / "figure.png").shape[1]
    assert saved_width <= op.fig.get_figwidth() * 50 + 1
