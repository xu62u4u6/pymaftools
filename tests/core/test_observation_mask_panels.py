"""Tests for ObservationMask.from_panels."""

import pandas as pd
import pytest

from pymaftools import ObservationMask, PivotTable

FEATURES = ["TP53", "KRAS", "EGFR"]
PANELS = {"panel_small": ["TP53", "KRAS"], "panel_large": ["TP53", "KRAS", "EGFR", "ALK"]}


def test_from_panels_builds_expected_mask():
    mask = ObservationMask.from_panels(
        FEATURES, {"S1": "panel_small", "S2": "panel_large"}, PANELS
    )
    frame = mask.to_frame()

    assert frame.index.tolist() == FEATURES
    assert frame.columns.tolist() == ["S1", "S2"]
    assert frame["S1"].tolist() == [True, True, False]
    assert frame["S2"].tolist() == [True, True, True]
    assert all(dtype == bool for dtype in frame.dtypes)


def test_from_panels_accepts_series_and_keeps_sample_order():
    sample_to_panel = pd.Series(
        ["panel_large", "panel_small", "panel_small"], index=["S3", "S1", "S2"]
    )
    frame = ObservationMask.from_panels(FEATURES, sample_to_panel, PANELS).to_frame()

    assert frame.columns.tolist() == ["S3", "S1", "S2"]
    assert frame.loc["EGFR"].tolist() == [True, False, False]


def test_from_panels_unknown_panel_lists_missing_and_valid():
    with pytest.raises(KeyError) as excinfo:
        ObservationMask.from_panels(
            FEATURES, {"S1": "panel_small", "S2": "panel_v9"}, PANELS
        )

    message = str(excinfo.value)
    assert "panel_v9" in message
    assert "panel_small" in message and "panel_large" in message


def test_from_panels_rejects_duplicate_features():
    with pytest.raises(ValueError, match="TP53"):
        ObservationMask.from_panels(["TP53", "TP53"], {"S1": "panel_small"}, PANELS)


def test_from_panels_rejects_duplicate_samples():
    sample_to_panel = pd.Series(["panel_small", "panel_large"], index=["S1", "S1"])
    with pytest.raises(ValueError, match="S1"):
        ObservationMask.from_panels(FEATURES, sample_to_panel, PANELS)


def test_from_panels_rejects_sample_without_panel():
    sample_to_panel = pd.Series(["panel_small", None], index=["S1", "S2"])
    with pytest.raises(ValueError, match="S2"):
        ObservationMask.from_panels(FEATURES, sample_to_panel, PANELS)


def test_from_panels_rejects_string_gene_list():
    with pytest.raises(TypeError, match="string"):
        ObservationMask.from_panels(FEATURES, {"S1": "single"}, {"single": "TP53"})


def test_from_panels_integrates_with_scientific_context_and_frequency():
    table = PivotTable(
        pd.DataFrame(
            {
                "S1": ["Missense_Mutation", False, False],
                "S2": [False, "Missense_Mutation", "Missense_Mutation"],
                "S3": [False, False, "Nonsense_Mutation"],
                "S4": ["Nonsense_Mutation", False, False],
            },
            index=FEATURES,
        )
    )
    mask = ObservationMask.from_panels(
        table.index,
        {
            "S1": "panel_small",
            "S2": "panel_large",
            "S3": "panel_large",
            "S4": "panel_small",
        },
        PANELS,
    )

    contextual = table.with_scientific_context(observation_mask=mask)
    frequency = contextual.calculate_feature_frequency()

    # EGFR is covered only by panel_large (S2, S3): 2 / 2, not 2 / 4.
    assert frequency.to_dict() == {"TP53": 0.5, "KRAS": 0.25, "EGFR": 1.0}


def test_from_panels_flags_event_on_uncovered_gene():
    table = PivotTable(
        pd.DataFrame({"S1": [False, False, "Missense_Mutation"]}, index=FEATURES)
    )
    mask = ObservationMask.from_panels(table.index, {"S1": "panel_small"}, PANELS)

    contextual = table.with_scientific_context(observation_mask=mask)
    with pytest.raises(ValueError, match="EGFR"):
        contextual.calculate_feature_frequency()
