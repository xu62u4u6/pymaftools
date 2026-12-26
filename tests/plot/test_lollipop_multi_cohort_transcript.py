"""Multi-cohort lollipop plots require compatible transcripts and lengths."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pymaftools.plot import LollipopPlot


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _cohort(length: int, pos: int, refseq):
    return (
        length,
        [{"position": pos, "type": "Missense_Mutation", "count": 2}],
        [{"Start": 10, "End": 60, "Label": "DomainA"}],
        refseq,
    )


def test_matching_transcripts_succeed_and_display_transcript_id():
    cohorts = {
        "LUAD": _cohort(393, 175, "NM_000546.6"),
        "LUSC": _cohort(393, 248, "NM_000546.6"),
    }

    plot = LollipopPlot.plot_multi_cohort("TP53", cohorts, figsize=(10, 6))

    assert plot.transcript == "NM_000546.6"
    assert plot.summary()["transcript"] == "NM_000546.6"
    bottom_xlabel = plot.fig.axes[-1].get_xlabel()
    # GridSpec adds legend axis first; check the cohort subplot carrying an xlabel.
    xlabels = [ax.get_xlabel() for ax in plot.fig.axes if ax.get_xlabel()]
    assert any("NM_000546.6" in label for label in xlabels), (xlabels, bottom_xlabel)


def test_mismatched_refseq_id_raises_with_cohort_details_and_hint():
    cohorts = {
        "LUAD": _cohort(393, 175, "NM_000546.6"),
        "LUSC": _cohort(341, 175, "NM_001126114.2"),
    }

    with pytest.raises(ValueError) as excinfo:
        LollipopPlot.plot_multi_cohort("TP53", cohorts)

    message = str(excinfo.value)
    assert "different transcripts" in message
    assert "LUAD" in message and "NM_000546.6" in message and "393" in message
    assert "LUSC" in message and "NM_001126114.2" in message and "341" in message
    assert "get_protein_info" in message


def test_mismatched_refseq_id_with_same_length_still_raises():
    cohorts = {
        "LUAD": _cohort(393, 175, "NM_000546.6"),
        "ASC": _cohort(393, 175, "NM_000546.5"),
    }

    with pytest.raises(ValueError, match="different transcripts"):
        LollipopPlot.plot_multi_cohort("TP53", cohorts)


@pytest.mark.parametrize("missing", [None, "", "   ", np.nan, "NA", "."])
def test_mismatched_aa_length_with_missing_transcript_raises(missing):
    cohorts = {
        "LUAD": _cohort(393, 175, missing),
        "LUSC": _cohort(341, 175, None),
    }

    with pytest.raises(ValueError) as excinfo:
        LollipopPlot.plot_multi_cohort("TP53", cohorts)

    message = str(excinfo.value)
    assert "mismatched protein lengths" in message
    assert "LUAD" in message and "393" in message
    assert "LUSC" in message and "341" in message
    assert "<missing>" in message
    assert "get_protein_info" in message


def test_matching_length_with_one_missing_transcript_uses_known_transcript():
    cohorts = {
        "LUAD": _cohort(393, 175, None),
        "LUSC": _cohort(393, 248, "NM_000546.6"),
    }

    plot = LollipopPlot.plot_multi_cohort("TP53", cohorts, figsize=(10, 6))

    assert plot.transcript == "NM_000546.6"


def test_matching_length_with_all_missing_transcripts_succeeds():
    cohorts = {
        "LUAD": _cohort(393, 175, None),
        "LUSC": _cohort(393, 248, ""),
    }

    plot = LollipopPlot.plot_multi_cohort("TP53", cohorts, figsize=(10, 6))

    assert plot.transcript is None
    assert plot.summary()["transcript"] is None
