"""Signature exposure plot colour sampling regressions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from PIL import Image

from pymaftools.core.SignatureTable import SignatureTable


def _signature_table(n_signatures: int) -> SignatureTable:
    return SignatureTable(
        pd.DataFrame(
            np.ones((n_signatures, 2)),
            index=[f"SBS{i + 1}" for i in range(n_signatures)],
            columns=["S1", "S2"],
        )
    )


def test_stacked_bar_samples_continuous_colormap_across_full_range():
    table = _signature_table(20)
    fig, ax = plt.subplots()

    table.plot.stacked_bar(ax=ax, colormap="viridis", legend=False)

    colors = [to_hex(patch.get_facecolor()) for patch in ax.patches]
    assert len(set(colors)) == 20
    assert colors[0] == to_hex(plt.get_cmap("viridis")(0.0))
    assert colors[-1] == to_hex(plt.get_cmap("viridis")(1.0))
    plt.close(fig)


def test_stacked_bar_cycles_small_qualitative_palette_with_warning():
    table = _signature_table(12)
    fig, ax = plt.subplots()

    with pytest.warns(UserWarning, match=r"tab10.*10.*12.*tab20"):
        table.plot.stacked_bar(ax=ax, colormap="tab10", legend=False)

    # Two sample patches per signature: signature 11 cycles to tab10 colour 1.
    colors = [to_hex(patch.get_facecolor()) for patch in ax.patches]
    assert colors[0] == colors[20]
    plt.close(fig)


def test_colormap_warning_does_not_recommend_the_same_colormap():
    with pytest.warns(UserWarning, match="viridis") as record:
        _signature_table(21).plot.stacked_bar(legend=False)
    message = next(str(w.message) for w in record if "Qualitative" in str(w.message))
    assert "colormap='tab20'" not in message
    plt.close("all")


def test_stacked_bar_groups_samples_and_saves(tmp_path):
    table = SignatureTable(
        pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0, 5.0], [9.0, 8.0, 7.0, 6.0, 5.0]],
            index=["SBS1", "SBS4"],
            columns=["S1", "S2", "S3", "S4", "S5"],
        )
    )
    table.sample_metadata["subtype"] = ["LUSC", None, "LUAD", "LUSC", "LUAD"]
    path = tmp_path / "bars.png"
    plotter = table.plot

    ax = plotter.stacked_bar(group_col="subtype", save_path=str(path), figsize=(8, 4))

    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "S1",
        "S4",
        "S3",
        "S5",
        "S2",
    ]
    heights = [patch.get_height() for patch in ax.patches[:5]]
    assert heights == pytest.approx([0.1, 0.4, 0.3, 0.5, 0.2])
    assert ax.get_ylim() == (0, 1)
    assert [line.get_xdata()[0] for line in ax.lines] == [1.5, 3.5]
    assert [t.get_text() for t in ax.texts] == [
        "LUSC (n=2)",
        "LUAD (n=2)",
        "missing (n=1)",
    ]
    assert plotter.summary()["groups"] == {"LUSC": 2, "LUAD": 2, "missing": 1}
    with Image.open(path) as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=1)
    plt.close("all")


def test_stacked_bar_unknown_group_col_lists_columns():
    table = _signature_table(2)
    table.sample_metadata["subtype"] = ["A", "B"]
    with pytest.raises(ValueError, match="subtype"):
        table.plot.stacked_bar(group_col="stage")
