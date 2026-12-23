"""SmallVariationTable.collapse_classes(): coarser labels, same mutations.

Collapsing exists to make an oncoplot readable. It must never change which
cells are mutated: a class nobody mapped has to stay visible, because a cell
that silently turns into wild type lowers the reported mutation frequency.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from pymaftools import MAF, Cohort, PivotTable, load_example_maf
from pymaftools.core.class_counts import COLLAPSED_GROUP, TRUNCATING_CLASSES
from pymaftools.core.ObservationMask import ObservationMask
from pymaftools.core.SampleManifest import SampleManifest
from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.ColorManager import ColorManager

UNMAPPED = ["Silent", "Intron", "Splice_Region", "Unknown", "not a class"]


def _table(cells, samples=None):
    cells = np.array(cells, dtype=object)
    samples = samples or [f"S{i}" for i in range(cells.shape[1])]
    genes = [f"G{i}" for i in range(cells.shape[0])]
    return SmallVariationTable(pd.DataFrame(cells, index=genes, columns=samples))


def _labels(table):
    return pd.DataFrame(table).to_numpy().tolist()


@pytest.fixture
def every_class_table():
    """One row: each valid class, plus labels no mapping knows, plus wild type."""
    classes = list(dict.fromkeys([*MAF.valid_variant_classification, *UNMAPPED]))
    return _table([[*classes, "Multi_Hit", False]])


def test_default_mapping_puts_splice_and_start_stop_loss_in_truncating():
    truncating = {name for name, g in COLLAPSED_GROUP.items() if g == "Truncating"}
    assert truncating == set(TRUNCATING_CLASSES)
    assert {"Splice_Site", "Nonstop_Mutation", "Translation_Start_Site"} <= truncating
    assert set(COLLAPSED_GROUP) - truncating == {
        "Missense_Mutation",
        "In_Frame_Del",
        "In_Frame_Ins",
    }


def test_labels_become_groups_and_wild_type_stays_false():
    table = _table(
        [["Missense_Mutation", "Splice_Site", False], ["In_Frame_Del", "Multi_Hit", 0]]
    )
    assert _labels(table.collapse_classes()) == [
        ["Missense", "Truncating", False],
        ["In-frame", "Multi_Hit", 0],
    ]


def test_mapped_classes_do_not_warn(recwarn):
    _table([["Missense_Mutation", "Multi_Hit", False]]).collapse_classes()
    assert not list(recwarn)


@pytest.mark.parametrize("mapping", [None, {"Missense_Mutation": "Missense"}, {}])
def test_no_mutated_cell_becomes_wild_type(every_class_table, mapping):
    with pytest.warns(UserWarning, match="outside the mapping"):
        collapsed = every_class_table.collapse_classes(mapping)
    pd.testing.assert_frame_equal(
        pd.DataFrame(every_class_table.to_binary_table()),
        pd.DataFrame(collapsed.to_binary_table()),
    )
    # Visible on the plot as well: every mutated label has a non-white colour.
    labels = set(_labels(collapsed)[0]) - {False}
    assert all(to_hex(ColorManager.COLLAPSED_CMAP[x]) != "#ffffff" for x in labels)


def test_unmapped_classes_are_labelled_and_counted():
    table = _table([["Silent", "Silent", "Unknown", "odd", "Missense_Mutation"]])
    with pytest.warns(UserWarning) as caught:
        collapsed = table.collapse_classes()
    assert _labels(collapsed) == [["Other", "Other", "Unknown", "Other", "Missense"]]
    (message,) = [str(w.message) for w in caught]
    assert "4 mutated cell(s)" in message
    for counted in ("'Silent': 2", "'Unknown': 1", "'odd': 1"):
        assert counted in message
    assert "mapping=" in message and "filter_maf" in message


def test_custom_mapping_replaces_the_default():
    table = _table([["Missense_Mutation", "Nonsense_Mutation", "Unknown"]])
    with pytest.warns(UserWarning, match="'Missense_Mutation': 1"):
        collapsed = table.collapse_classes(
            {"Nonsense_Mutation": "LoF", "Unknown": "Unclassified"}
        )
    assert _labels(collapsed) == [["Other", "LoF", "Unclassified"]]


@pytest.mark.parametrize("group", [False, None, "", np.nan])
def test_mapping_to_wild_type_raises(group):
    with pytest.raises(ValueError, match="Silent.*filter_maf"):
        _table([["Silent"]]).collapse_classes({"Silent": group})


def test_frequencies_are_identical_on_real_data():
    with pytest.warns(UserWarning):  # the bundled MAF keeps Silent/Intron events
        table = load_example_maf("multisample").to_gene_table()
        collapsed = table.collapse_classes()
    pd.testing.assert_series_equal(
        table.calculate_feature_frequency(), collapsed.calculate_feature_frequency()
    )
    assert set(_labels(collapsed)[0]) <= {False, *ColorManager.COLLAPSED_CMAP}


def test_context_order_and_provenance_survive_and_source_is_untouched():
    table = _table(
        [["Missense_Mutation", False, "Splice_Site"], [False, "Multi_Hit", False]],
        samples=["S2", "S0", "S1"],
    )
    table.index.name, table.columns.name = "gene", "sample"
    table.feature_metadata["pathway"] = ["RTK", "PI3K"]
    table.sample_metadata["cohort"] = ["X", "Y", "X"]
    observed = pd.DataFrame(True, index=table.index, columns=table.columns)
    observed.loc["G1", "S2"] = False
    manifest = pd.DataFrame(
        {"patient_id": ["P0", "P1", "P2"], "eligible": True}, index=["S0", "S1", "S2"]
    )
    table = table.with_scientific_context(
        sample_manifest=SampleManifest(manifest),
        observation_mask=ObservationMask(observed),
    ).add_freq()
    table.attrs["pymaftools_inputs"] = [{"path": "a.maf", "sha256": "0"}]
    before = table.copy()

    collapsed = table.collapse_classes()

    assert type(collapsed) is SmallVariationTable
    pd.testing.assert_index_equal(collapsed.index, table.index)
    pd.testing.assert_index_equal(collapsed.columns, table.columns)
    pd.testing.assert_frame_equal(collapsed.feature_metadata, table.feature_metadata)
    pd.testing.assert_frame_equal(collapsed.sample_metadata, table.sample_metadata)
    pd.testing.assert_frame_equal(
        collapsed.observation_mask.to_frame(), table.observation_mask.to_frame()
    )
    assert set(collapsed.sample_manifest.eligible_samples) == {"S0", "S1", "S2"}
    assert collapsed.attrs["pymaftools_inputs"] == table.attrs["pymaftools_inputs"]
    # Frequencies use the same observed denominators.
    pd.testing.assert_series_equal(
        collapsed.add_freq().feature_metadata["freq"], table.feature_metadata["freq"]
    )

    collapsed.feature_metadata["pathway"] = "edited"
    pd.testing.assert_frame_equal(pd.DataFrame(table), pd.DataFrame(before))
    pd.testing.assert_frame_equal(table.feature_metadata, before.feature_metadata)


def test_collapsed_colours_reuse_the_existing_maps():
    cmap = ColorManager().get_cmap("collapsed")
    assert cmap == ColorManager.COLLAPSED_CMAP
    for group in ("Missense", "Truncating", "In-frame", "Other"):
        assert cmap[group] == ColorManager.FUNCTIONAL_CMAP[group]
    for label in ("Multi_Hit", "Unknown"):
        assert cmap[label] == ColorManager.NONSYNONYMOUS_CMAP[label]


def test_oncoplot_legend_lists_the_collapsed_groups():
    table = _table([["Missense_Mutation", "Splice_Site", "Multi_Hit", False]])
    collapsed = table.collapse_classes()
    op = collapsed.plot.oncoplot(figsize=(6, 3), cmap="collapsed").main().render()
    legend = op.legend_manager.legend_dict["Mutation"]
    assert set(legend) == {"Missense", "Truncating", "Multi_Hit"}
    plt.close("all")


def _drawn(table, **oncoplot_options):
    """``{label: cell colour}`` and the legend of a rendered one-gene oncoplot."""
    op = table.plot.oncoplot(figsize=(6, 3), **oncoplot_options).main().render()
    op.fig.canvas.draw()
    faces = op.ax_heatmap.collections[0].get_facecolors()
    colours = dict(zip(_labels(table)[0], map(to_hex, faces)))
    plt.close("all")
    return colours, op.legend_manager.legend_dict["Mutation"]


@pytest.mark.filterwarnings("ignore:collapse_classes")
@pytest.mark.parametrize("cmap", ["collapsed", "nonsynonymous", {"Truncating": "red"}])
@pytest.mark.parametrize(
    "mapping", [None, {"Nonsense_Mutation": "LoF", "Missense_Mutation": "Changed"}]
)
def test_every_collapsed_group_is_drawn_and_listed_in_the_legend(mapping, cmap):
    """A colour map without the group would show a mutated cell as wild type."""
    raw = _table(
        [["Missense_Mutation", "Nonsense_Mutation", "Silent", "Fusion", "Unknown"]]
        + [["Multi_Hit", False, False, False, False]]
    )
    # Same chain as a real figure: the table is a copy of a copy by then.
    table = raw.collapse_classes(mapping).add_freq().sort_features(by="freq")
    colours, legend = _drawn(table.subset(features=["G0"]), cmap=cmap)
    assert len(colours) == 4  # Silent and Fusion are both "Other"
    assert "#ffffff" not in colours.values()
    assert {label: to_hex(colour) for label, colour in legend.items()} == colours


@pytest.mark.parametrize("container", ["table", "cohort"])
def test_custom_groups_are_still_coloured_after_an_hdf5_round_trip(tmp_path, container):
    raw = _table([["Missense_Mutation", "Nonsense_Mutation", False]])
    table = raw.collapse_classes(
        {"Missense_Mutation": "Changed", "Nonsense_Mutation": "LoF"}
    )
    path = str(tmp_path / "collapsed.h5")
    if container == "table":
        table.to_h5(path)
        raw.to_h5(str(tmp_path / "raw.h5"))
        reloaded = SmallVariationTable.read_h5(path)
        raw_reloaded = SmallVariationTable.read_h5(str(tmp_path / "raw.h5"))
    else:
        cohort = Cohort(name="C", description="")
        cohort.add_table(table, "collapsed")
        cohort.add_table(raw, "raw")
        cohort.to_h5(path)
        tables = Cohort.read_h5(path).tables
        reloaded, raw_reloaded = tables["collapsed"], tables["raw"]
    colours, legend = _drawn(reloaded)
    assert "#ffffff" not in (colours["Changed"], colours["LoF"])
    assert set(legend) == {"Changed", "LoF"}
    assert not raw_reloaded._classes_collapsed


def test_merged_collapsed_tables_are_still_coloured():
    tables = [
        _table([["Missense_Mutation", False]], samples=samples).collapse_classes()
        for samples in (["A", "B"], ["C", "D"])
    ]
    colours, _ = _drawn(PivotTable.merge(tables))
    assert colours["Missense"] == ColorManager.COLLAPSED_CMAP["Missense"].lower()


def test_raw_tables_keep_their_colour_map():
    table = _table([["Missense_Mutation", "Fusion", "Silent", False]])
    op = table.plot.oncoplot().main()
    assert op.tracks[-1].cmap_dict == ColorManager.NONSYNONYMOUS_CMAP
