"""differential_expression(): statistics, kept genes, contrast metadata, errors."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests

import pymaftools
from pymaftools.core.ExpressionTable import ExpressionTable
from pymaftools.provenance import get_provenance


def _log2_table(n_genes=30, n_per_group=8):
    rng = np.random.default_rng(1)
    values = rng.normal(6, 1, (n_genes, 2 * n_per_group))
    values[0, n_per_group:] += 5
    values[1, n_per_group:] -= 5
    columns = [f"S{i}" for i in range(2 * n_per_group)]
    table = ExpressionTable(
        pd.DataFrame(values, index=[f"G{i}" for i in range(n_genes)], columns=columns)
    )
    table.sample_metadata["subtype"] = ["LUAD"] * n_per_group + ["LUSC"] * n_per_group
    return table


@pytest.mark.parametrize("method", ["welch", "student", "mann_whitney"])
def test_matches_scipy_and_keeps_every_gene(method):
    table = _log2_table()
    values = pd.DataFrame(table).copy()

    result = table.differential_expression("subtype", "LUSC", "LUAD", method=method)

    target, control = values.iloc[:, 8:], values.iloc[:, :8]
    if method == "mann_whitney":
        expected = [
            mannwhitneyu(target.loc[g], control.loc[g])[1] for g in values.index
        ]
    else:
        expected = [
            ttest_ind(target.loc[g], control.loc[g], equal_var=method == "student")[1]
            for g in values.index
        ]
    stats = table.feature_metadata
    assert result is table
    assert len(stats) == 30
    np.testing.assert_allclose(stats["pvalue"], expected)
    np.testing.assert_allclose(
        stats["padj"], multipletests(expected, method="fdr_bh")[1]
    )
    np.testing.assert_allclose(
        stats["log2FoldChange"], target.mean(axis=1) - control.mean(axis=1)
    )
    pd.testing.assert_frame_equal(pd.DataFrame(table), values)
    assert list(table.find_deg(log2fc=3).index.sort_values()) == ["G0", "G1"]


def test_contrast_and_provenance_travel_with_the_table():
    table = _log2_table()
    table.differential_expression("subtype", "LUSC", "LUAD")

    subset = table.subset(features=["G0", "G5"])
    contrast = subset.feature_metadata.attrs["differential_expression"]
    assert contrast == {
        "group_col": "subtype",
        "target": "LUSC",
        "control": "LUAD",
        "method": "welch",
        "data_scale": "log2",
        "n_target": 8,
        "n_control": 8,
    }
    provenance = get_provenance(table.find_deg())
    assert provenance["analysis"] == "differential_expression"
    assert provenance["sample_universe"]["n_samples"] == 16
    json.loads(pymaftools.to_json(provenance))


def test_missing_values_and_constant_genes_keep_their_row():
    table = _log2_table()
    table.loc["G2"] = 4.0  # constant: a t-test is undefined
    table.iloc[3, :7] = np.nan  # one control value left
    table.iloc[4, 0] = np.nan  # still testable without that sample

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table.differential_expression("subtype", "LUSC", "LUAD")

    stats = table.feature_metadata
    assert stats.loc[["G2", "G3"], ["pvalue", "padj"]].isna().all().all()
    row = pd.DataFrame(table).loc["G4"]
    assert stats.loc["G4", "pvalue"] == pytest.approx(
        ttest_ind(row.iloc[8:], row.iloc[1:8], equal_var=False)[1]
    )
    assert stats["padj"].notna().sum() == 28


def test_linear_scale_is_log_transformed():
    log2_table = _log2_table()
    log2_table.iloc[:, :] = np.abs(log2_table.to_numpy())
    linear = ExpressionTable(2 ** pd.DataFrame(log2_table) - 1)
    linear.sample_metadata["subtype"] = log2_table.sample_metadata["subtype"]

    log2_table.differential_expression("subtype", "LUSC", "LUAD")
    linear.differential_expression("subtype", "LUSC", "LUAD", data_scale="linear")

    np.testing.assert_allclose(
        linear.feature_metadata["log2FoldChange"],
        log2_table.feature_metadata["log2FoldChange"],
    )


def test_wrong_scale_warns_and_bad_input_raises():
    table = _log2_table()
    table.iloc[0, 0] = 5000
    with pytest.warns(UserWarning, match="data_scale='linear'"):
        table.differential_expression("subtype", "LUSC", "LUAD")

    table.iloc[0, 0] = -np.inf
    with pytest.raises(ValueError, match="infinity"):
        table.differential_expression("subtype", "LUSC", "LUAD")
    table.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        table.differential_expression("subtype", "LUSC", "LUAD", data_scale="linear")
    with pytest.raises(ValueError, match="mann_whitney"):
        table.differential_expression("subtype", "LUSC", "LUAD", method="anova")
    with pytest.raises(ValueError, match="deseq2"):
        table.differential_expression("subtype", "LUSC", "LUAD", data_scale="counts")
    with pytest.raises(ValueError, match="LUAD.*LUSC"):
        table.differential_expression("subtype", "ASC", "LUAD")
    table.sample_metadata["single"] = ["A"] + ["B"] * 15
    with pytest.raises(ValueError, match="at least 2"):
        table.differential_expression("single", "A", "B")


def test_error_messages_point_to_differential_expression():
    table = _log2_table()
    for call in (table.find_deg, table.plot.volcano):
        with pytest.raises(ValueError) as error:
            call()
        for word in ("differential_expression", "deseq2", "log2FoldChange", "padj"):
            assert word in str(error.value)
    with pytest.raises(ValueError, match="differential_expression"):
        table.deseq2("subtype", "LUSC", "LUAD")
