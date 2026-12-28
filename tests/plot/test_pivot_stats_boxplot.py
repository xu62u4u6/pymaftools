"""boxplot(): direct feature lookup, points overlay, recorded statistics."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

from pymaftools.core.PivotTable import PivotTable
from pymaftools.core.SignatureTable import SignatureTable


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    table = SignatureTable(
        pd.DataFrame(
            rng.random((2, 12)),
            index=["SBS1", "SBS4"],
            columns=[f"S{i}" for i in range(12)],
        )
    )
    table.sample_metadata["subtype"] = ["LUAD"] * 6 + ["LUSC"] * 6
    return table


def test_feature_row_is_plotted_and_statistics_recorded(table):
    plotter = table.plot
    ax = plotter.boxplot(group_col="subtype", test_col="SBS4", figsize=(4, 5))

    summary = plotter.summary()
    row = pd.DataFrame(table).loc["SBS4"]
    comparison = summary["comparisons"][0]
    assert ax.get_ylabel() == "SBS4"
    assert summary["figsize_in"] == [4.0, 5.0]
    assert summary["value_source"] == "feature"
    assert summary["test"] == "Mann-Whitney"
    assert comparison["groups"] == ["LUAD", "LUSC"]
    assert comparison["pvalue"] == pytest.approx(
        mannwhitneyu(row.iloc[:6], row.iloc[6:]).pvalue
    )
    assert "SBS4" not in table.sample_metadata.columns


def test_metadata_column_wins_over_feature(table):
    table.sample_metadata["SBS4"] = np.arange(12.0)
    plotter = table.plot
    plotter.boxplot(group_col="subtype", test_col="SBS4")
    assert plotter.summary()["value_source"] == "sample_metadata"


def test_missing_feature_values_are_not_counted(table):
    table.loc["SBS4", "S0"] = np.nan
    plotter = table.plot
    plotter.boxplot(group_col="subtype", test_col="SBS4")
    assert plotter.summary()["groups"] == {"LUAD": 5, "LUSC": 6}


def test_show_points_draws_every_sample_reproducibly(table):
    def offsets():
        ax = table.plot.boxplot(group_col="subtype", test_col="SBS4", show_points=True)
        return np.vstack([c.get_offsets() for c in ax.collections])

    first = offsets()
    assert len(first) == 12
    np.testing.assert_array_equal(first, offsets())


def test_unusable_features_raise(table):
    with pytest.raises(ValueError, match="SBS99.*features either.*SBS1"):
        table.plot.boxplot(group_col="subtype", test_col="SBS99")
    mutations = PivotTable(
        pd.DataFrame([["WT", "Missense"]], index=["TP53"], columns=["S0", "S1"])
    )
    mutations.sample_metadata["subtype"] = ["A", "B"]
    with pytest.raises(ValueError, match="non-numeric"):
        mutations.plot.boxplot(group_col="subtype", test_col="TP53")


def test_new_accessor_explains_how_to_save(table, tmp_path):
    table.plot.boxplot(group_col="subtype", test_col="SBS4")
    with pytest.raises(RuntimeError, match="plotter = table.plot"):
        table.plot.save(tmp_path / "figure.png")
    with pytest.raises(RuntimeError, match="plotter = table.plot"):
        table.plot.summary()
