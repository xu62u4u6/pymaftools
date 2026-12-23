"""Every mutated cell of an oncoplot is visible and named in the legend.

A class the colour map does not name used to be drawn white, exactly like wild
type, so the figure showed fewer mutations than the table holds.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgb

from pymaftools import Cohort, PivotTable, load_example_maf
from pymaftools.core.ObservationMask import ObservationMask
from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.ColorManager import ColorManager

WHITE = "#ffffff"
CUSTOM_GROUPS = {"Missense_Mutation": "Changed", "Nonsense_Mutation": "LoF"}


def _table(*rows, samples=None):
    """One gene per row of cell labels."""
    cells = np.array(rows, dtype=object)
    samples = samples or [f"S{i}" for i in range(cells.shape[1])]
    genes = [f"G{i}" for i in range(cells.shape[0])]
    return SmallVariationTable(pd.DataFrame(cells, index=genes, columns=samples))


def _drawn(table, cmap="nonsynonymous", method="main"):
    """Colour of every cell, row by row, and the legend of the rendered plot."""
    op = getattr(table.plot.oncoplot(figsize=(6, 3), cmap=cmap), method)().render()
    op.fig.canvas.draw()
    colours = [to_hex(face) for face in op.ax_heatmap.collections[0].get_facecolors()]
    plt.close("all")
    legend = op.legend_manager.legend_dict["Mutation"]
    return colours, {label: to_hex(colour) for label, colour in legend.items()}


@pytest.mark.parametrize("method", ["main", "mutation_heatmap"])
@pytest.mark.parametrize(
    "cmap", ["nonsynonymous", "all_mutation", {"Missense_Mutation": "gray"}]
)
def test_raw_classes_outside_the_map_are_drawn_and_listed(cmap, method):
    classes = ["Missense_Mutation", "Silent", "Splice_Region", "Fusion", "Unknown"]
    colours, legend = _drawn(_table([*classes, False]), cmap, method)
    assert dict(zip(classes, colours)) == legend
    assert WHITE not in legend.values()
    assert len(set(legend.values())) == len(classes)
    assert colours[-1] == WHITE


def test_known_classes_keep_their_house_colour():
    _, legend = _drawn(_table(["Intron", "Silent", "Unknown", "Truncating"]))
    assert legend == {
        "Intron": ColorManager.ALL_MUTATION_CMAP["Intron"].lower(),
        # Not the near-white "#eeeeee" of ALL_MUTATION_CMAP.
        "Silent": ColorManager.FUNCTIONAL_CMAP["Silent"].lower(),
        "Unknown": ColorManager.NONSYNONYMOUS_CMAP["Unknown"].lower(),
        "Truncating": ColorManager.COLLAPSED_CMAP["Truncating"].lower(),
    }


def test_generated_colours_are_visible_and_not_reused():
    cmap = ColorManager.ALL_MUTATION_CMAP
    labels = [f"class {i}" for i in range(12)]
    extended = ColorManager().extend_cmap(cmap, labels)
    generated = [extended[label] for label in labels]
    assert len(set(generated)) == len(labels)
    assert not set(generated) & {to_hex(colour) for colour in cmap.values()}
    distance = np.linalg.norm(1 - np.array([to_rgb(c) for c in generated]), axis=1)
    assert distance.min() > 0.25
    assert not set(labels) & cmap.keys(), "the given map must not change"


def test_the_bundled_unfiltered_maf_has_no_white_mutation():
    table = load_example_maf("multisample").to_gene_table()
    colours, legend = _drawn(table)
    mutated = pd.DataFrame(table.to_binary_table()).to_numpy().ravel()
    assert [colour != WHITE for colour in colours] == mutated.tolist()
    classes = set(pd.DataFrame(table).to_numpy().ravel()) - {False}
    assert set(legend) == classes


def test_a_table_whose_classes_are_all_in_the_map_keeps_the_map():
    table = _table([*ColorManager.NONSYNONYMOUS_CMAP][1:] + [False])
    op = table.plot.oncoplot().main()
    assert op.tracks[0].cmap_dict == ColorManager.NONSYNONYMOUS_CMAP


def test_blank_cells_stay_blank():
    table = _table(["Splice_Region", False, "False", "", None, np.nan, 0])
    colours, legend = _drawn(table)
    assert set(legend) == {"Splice_Region"}
    assert colours[1:] == [WHITE] * 6


def test_unobserved_cells_stay_hatched():
    table = _table(["Splice_Region", False, False])
    observed = pd.DataFrame(True, index=table.index, columns=table.columns)
    observed.loc["G0", "S2"] = False
    table = table.with_scientific_context(observation_mask=ObservationMask(observed))
    op = table.plot.oncoplot(figsize=(6, 3)).main().render()
    legend = op.legend_manager.legend_dict["Mutation"]
    hatched = [patch.get_x() for patch in op.ax_heatmap.patches if patch.get_hatch()]
    plt.close("all")
    assert set(legend) == {"Splice_Region", "Not assessed"}
    assert hatched == [2]


def test_the_copy_number_map_leaves_the_neutral_state_blank():
    table = PivotTable(pd.DataFrame([["AMP", "DEL", "Neutral"]], index=["EGFR"]))
    colours, legend = _drawn(table, "cnv")
    assert set(legend) == {"AMP", "DEL"}
    assert colours[2] == WHITE


def test_a_boolean_table_is_not_a_blank_figure():
    table = _table(["Missense_Mutation", False]).to_binary_table()
    colours, legend = _drawn(table)
    assert colours[0] != WHITE and colours[1] == WHITE
    assert legend == {True: colours[0]}


@pytest.mark.filterwarnings("ignore:collapse_classes")
@pytest.mark.parametrize("cmap", ["collapsed", "nonsynonymous", {"Truncating": "red"}])
@pytest.mark.parametrize("mapping", [None, CUSTOM_GROUPS])
def test_every_collapsed_group_is_drawn_and_listed(mapping, cmap):
    raw = _table(
        ["Missense_Mutation", "Nonsense_Mutation", "Silent", "Fusion", "Unknown"]
    )
    table = raw.collapse_classes(mapping)
    colours, legend = _drawn(table, cmap)
    assert dict(zip(pd.DataFrame(table).iloc[0], colours)) == legend
    assert len(legend) == 4  # Silent and Fusion are both "Other"
    assert WHITE not in legend.values()


@pytest.mark.parametrize("route", ["merge", "table_h5", "cohort_h5"])
def test_custom_groups_stay_visible_after_merge_and_hdf5(tmp_path, route):
    collapsed = _table(["Missense_Mutation", "Nonsense_Mutation", False])
    collapsed = collapsed.collapse_classes(CUSTOM_GROUPS)
    path = str(tmp_path / "collapsed.h5")
    if route == "merge":
        other = _table(["Missense_Mutation"], samples=["T0"])
        table = PivotTable.merge([collapsed, other.collapse_classes(CUSTOM_GROUPS)])
    elif route == "table_h5":
        collapsed.to_h5(path)
        table = SmallVariationTable.read_h5(path)
    else:
        cohort = Cohort(name="C", description="")
        cohort.add_table(collapsed, "collapsed")
        cohort.to_h5(path)
        table = Cohort.read_h5(path).tables["collapsed"]
    colours, legend = _drawn(table)
    assert set(legend) == {"Changed", "LoF"}
    assert dict(zip(("Changed", "LoF"), colours)) == legend
    assert WHITE not in legend.values()
    assert colours[2] == WHITE
