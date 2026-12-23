"""A mutation with no Variant_Classification is still a mutation ("Unknown")."""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from pymaftools.core.MAF import MAF
from pymaftools.plot.ColorManager import ColorManager
from pymaftools.plot.wes import mutation_burden_by_class, plot_rainfall

MISSING = [np.nan, "", "   "]


def _maf(classes, genes=None, samples=None, positions=None):
    n = len(classes)
    frame = pd.DataFrame(
        {
            "Hugo_Symbol": genes or ["TP53"] * n,
            "sample_ID": samples or ["S1"] * n,
            "Variant_Classification": classes,
            "Chromosome": ["17"] * n,
            "Start_Position": positions or list(range(100, 100 + n)),
        }
    )
    frame.index = [f"m{i}" for i in range(n)]
    return MAF(frame)


def _messages(caught):
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("missing", MISSING)
@pytest.mark.parametrize("builder", ["to_gene_table", "to_mutation_table"])
def test_missing_class_is_mutated_and_warned_once(builder, missing):
    maf = _maf([missing])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = getattr(maf, builder)()

    assert table.iloc[0, 0] == "Unknown"
    assert bool(table.to_binary_table().iloc[0, 0])
    assert len(caught) == 1, _messages(caught)
    assert "1 event(s)" in _messages(caught)[0]
    assert "Fill Variant_Classification" in _messages(caught)[0]
    # The caller's MAF is not rewritten.
    original = maf["Variant_Classification"].iloc[0]
    assert pd.isna(original) if pd.isna(missing) else original == missing


def test_missing_class_plus_another_event_is_multi_hit():
    with pytest.warns(UserWarning, match="1 event"):
        table = _maf([np.nan, "Missense_Mutation"]).to_gene_table()

    assert table.loc["TP53", "S1"] == "Multi_Hit"


def test_unrecognised_class_keeps_its_label():
    with pytest.warns(UserWarning, match="non-nonsynonymous"):
        table = _maf(["Fusion"]).to_gene_table()

    assert table.loc["TP53", "S1"] == "Fusion"


@pytest.mark.parametrize("missing", MISSING)
def test_class_counts_agree_and_warn_once(missing):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        counts = _maf([missing]).to_variant_class_counts()

    assert counts.decode_cell("TP53", "S1") == {"Unknown": 1}
    assert len(caught) == 1, _messages(caught)


@pytest.mark.parametrize("missing", MISSING)
def test_filter_maf_drops_the_row_and_says_how_many(missing):
    maf = _maf([missing, "Missense_Mutation"])
    with pytest.warns(UserWarning, match=r"dropped 1 event\(s\) with a missing"):
        filtered = maf.filter_maf(MAF.nonsynonymous_types)

    assert len(filtered) == 1


def test_complete_maf_emits_no_warning():
    maf = _maf(["Missense_Mutation", "Silent"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        maf.filter_maf(MAF.nonsynonymous_types).to_gene_table()
        maf.filter_maf(MAF.nonsynonymous_types).to_mutation_table()


@pytest.mark.parametrize("missing", MISSING)
def test_burden_by_class_counts_the_row(missing):
    burden = mutation_burden_by_class(_maf([missing, "Missense_Mutation"]))

    assert burden.loc["S1", "Unknown"] == 1
    assert burden.to_numpy().sum() == 2


def test_rainfall_draws_a_missing_class_that_has_a_distance():
    fig = plot_rainfall(
        _maf(["Missense_Mutation", np.nan, "Missense_Mutation"]),
        color_by="variant_classification",
        detect_kataegis=False,
    )
    drawn = sum(len(c.get_offsets()) for c in fig.axes[0].collections)
    plt.close(fig)

    assert drawn == 2


@pytest.mark.parametrize("show_all", [False, True])
@pytest.mark.parametrize("cmap", ["nonsynonymous", "all_mutation", "custom"])
def test_oncoplot_colours_and_lists_unknown(cmap, show_all):
    with pytest.warns(UserWarning):
        table = _maf([np.nan], samples=["S1"]).to_gene_table(samples=["S1", "S2"])
    colour = ColorManager.NONSYNONYMOUS_CMAP["Unknown"]
    custom = {"False": "#FFFFFF", "Missense_Mutation": "gray"}

    oncoplot = table.plot.oncoplot(
        figsize=(6, 5), cmap=custom if cmap == "custom" else cmap
    )
    oncoplot.main(show_all_categories=show_all).render()
    track = oncoplot.tracks[0]
    cells = next(ax for ax in oncoplot.fig.axes if ax.collections).collections[0]
    cells.update_scalarmappable()
    faces = cells.get_facecolors().reshape(-1, 4)
    plt.close("all")

    assert track.legend_entries()["Mutation"]["Unknown"] == colour
    assert np.allclose(faces[0], to_rgba(colour))
    assert not np.allclose(faces[0], faces[1])
    assert "Unknown" not in custom
