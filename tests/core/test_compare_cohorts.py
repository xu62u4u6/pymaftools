"""Denominators, confidence intervals and warnings of ``compare_cohorts``."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.core.SampleManifest import SampleManifest
from pymaftools.provenance import get_provenance

LUAD_SAMPLES = [f"LUAD{i}" for i in range(490)]
LUSC_SAMPLES = [f"LUSC{i}" for i in range(468)]
LUAD_MUTATED_SAMPLE_COUNT = 469
LUSC_MUTATED_SAMPLE_COUNT = 462

# Samples with a nonsynonymous mutation (LUAD of 490, LUSC of 468) per gene in
# the 958-sample TCGA lung cohort. The whole panel is needed: the FDR of one
# gene depends on every gene tested.
TCGA_LUNG_MUTATED = {
    "ABCA13": (67, 56),
    "ADAMTS12": (84, 76),
    "ADGRB3": (57, 71),
    "ADGRG4": (80, 43),
    "AHNAK2": (62, 46),
    "ANK2": (93, 67),
    "APOB": (88, 72),
    "CDH10": (78, 92),
    "CNTNAP2": (63, 59),
    "CNTNAP5": (62, 72),
    "COL11A1": (100, 74),
    "CSMD1": (92, 70),
    "CSMD2": (66, 68),
    "CSMD3": (190, 201),
    "CUBN": (52, 66),
    "DMD": (71, 59),
    "DNAH5": (59, 81),
    "DNAH7": (49, 71),
    "DNAH8": (55, 81),
    "DNAH9": (82, 68),
    "DST": (64, 56),
    "ERICH3": (75, 73),
    "FAM135B": (66, 110),
    "FAT3": (92, 71),
    "FAT4": (75, 57),
    "FLG": (113, 77),
    "HCN1": (46, 77),
    "HMCN1": (71, 53),
    "KMT2D": (30, 103),
    "KRAS": (136, 8),
    "LRP1B": (162, 156),
    "LRP2": (57, 72),
    "MUC16": (192, 186),
    "MUC17": (86, 78),
    "NAV3": (99, 96),
    "NEB": (49, 63),
    "NPAP1": (77, 37),
    "OBSCN": (64, 53),
    "PAPPA2": (83, 87),
    "PCDH11X": (74, 69),
    "PCDH15": (90, 89),
    "PCLO": (88, 82),
    "PEG3": (67, 54),
    "PKHD1": (58, 87),
    "PKHD1L1": (58, 80),
    "PLXNA4": (43, 63),
    "RELN": (67, 76),
    "RYR1": (78, 69),
    "RYR2": (175, 172),
    "RYR3": (83, 93),
    "SI": (70, 75),
    "SPTA1": (107, 91),
    "SYNE1": (54, 151),
    "TNN": (63, 50),
    "TNR": (84, 65),
    "TP53": (238, 385),
    "TTN": (218, 339),
    "USH2A": (147, 150),
    "XIRP2": (114, 100),
    "ZFHX4": (150, 140),
    "ZNF536": (99, 63),
    "ZNF804A": (76, 71),
}


def _cohort(samples, gene_counts, mutated_sample_count):
    """MAF with the given mutated-sample counts, spread over the first
    ``mutated_sample_count`` samples so that each of them has an event."""
    rows = []
    start = 0
    for gene, count in gene_counts.items():
        for offset in range(count):
            sample = samples[(start + offset) % mutated_sample_count]
            rows.append((gene, sample, sample, "Missense_Mutation"))
        start += count
    return MAF(
        pd.DataFrame(
            rows,
            columns=[
                "Hugo_Symbol",
                "sample_ID",
                "Tumor_Sample_Barcode",
                "Variant_Classification",
            ],
        )
    )


@pytest.fixture(scope="module")
def lung_cohorts():
    luad = _cohort(
        LUAD_SAMPLES,
        {gene: counts[0] for gene, counts in TCGA_LUNG_MUTATED.items()},
        LUAD_MUTATED_SAMPLE_COUNT,
    )
    lusc = _cohort(
        LUSC_SAMPLES,
        {gene: counts[1] for gene, counts in TCGA_LUNG_MUTATED.items()},
        LUSC_MUTATED_SAMPLE_COUNT,
    )
    assert luad["sample_ID"].nunique() == LUAD_MUTATED_SAMPLE_COUNT
    assert lusc["sample_ID"].nunique() == LUSC_MUTATED_SAMPLE_COUNT
    return luad, lusc


def _manifest(samples):
    return SampleManifest(
        pd.DataFrame({"patient_id": samples, "eligible": True}, index=samples)
    )


@pytest.mark.parametrize("declare", [list, _manifest], ids=["ids", "manifest"])
def test_full_denominators_restore_the_significant_genes(lung_cohorts, declare):
    luad, lusc = lung_cohorts
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # nothing to warn about
        result = luad.compare_cohorts(
            lusc,
            cohort1_name="LUAD",
            cohort2_name="LUSC",
            cohort1_samples=declare(LUAD_SAMPLES),
            cohort2_samples=declare(LUSC_SAMPLES),
        ).set_index("gene")
    assert result["LUAD_denominator"].eq(490).all()
    assert result["LUSC_denominator"].eq(468).all()
    assert result.loc["FLG", "adjusted_p_value"] == pytest.approx(0.0567, abs=1e-4)
    assert result.loc["DNAH8", "adjusted_p_value"] == pytest.approx(0.0376, abs=1e-4)
    parameters = get_provenance(result)["parameters"]
    assert parameters["cohort1_sample_count"] == 490
    assert parameters["cohort2_sample_count"] == 468


def test_event_only_denominators_warn_and_flip_the_same_genes(lung_cohorts):
    luad, lusc = lung_cohorts
    with pytest.warns(UserWarning, match="cohort1_samples=") as caught:
        result = luad.compare_cohorts(lusc).set_index("gene")
    message = str(caught[0].message)
    assert "mutation_enrichment_test" in message
    assert caught[0].filename == __file__
    assert result["Cohort1_denominator"].eq(LUAD_MUTATED_SAMPLE_COUNT).all()
    assert result.loc["FLG", "adjusted_p_value"] < 0.05
    assert result.loc["DNAH8", "adjusted_p_value"] > 0.05


def test_full_denominators_agree_with_the_enrichment_test(lung_cohorts):
    luad, lusc = lung_cohorts
    compared = luad.compare_cohorts(
        lusc,
        cohort1_name="LUAD",
        cohort2_name="LUSC",
        cohort1_samples=LUAD_SAMPLES,
        cohort2_samples=LUSC_SAMPLES,
    ).set_index("gene")
    table = MAF.merge_mafs([luad, lusc]).to_pivot_table(
        samples=LUAD_SAMPLES + LUSC_SAMPLES
    )
    groups = pd.DataFrame(
        {"subtype": ["LUAD"] * 490 + ["LUSC"] * 468},
        index=LUAD_SAMPLES + LUSC_SAMPLES,
    )
    enriched = table.add_sample_metadata(groups).mutation_enrichment_test(
        "subtype", "LUAD", "LUSC"
    )
    columns = ["odds_ratio", "ci_low", "ci_high", "p_value", "adjusted_p_value"]
    np.testing.assert_allclose(
        compared.loc[enriched.index, columns], enriched[columns].astype(float)
    )


def test_only_the_missing_sample_list_is_named():
    maf = _cohort(["a", "b"], {"G": 2}, 2)
    with pytest.warns(UserWarning, match=r"without cohort2_samples, so"):
        maf.compare_cohorts(maf, cohort1_samples=["a", "b", "c"])


def test_silent_events_warn_and_name_the_cohort():
    clean = _cohort(["a", "b"], {"G": 2}, 2)
    silent = clean.copy()
    silent.loc[silent.index[0], "Variant_Classification"] = "Silent"
    samples = {"cohort1_samples": ["a", "b"], "cohort2_samples": ["a", "b"]}
    with pytest.warns(UserWarning, match=r"in Second: \['Silent'\].*filter_maf"):
        clean.compare_cohorts(
            silent, cohort1_name="First", cohort2_name="Second", **samples
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        clean.compare_cohorts(clean, **samples)


def test_sample_lists_are_validated():
    maf = _cohort(["a", "b"], {"G": 2}, 2)
    with pytest.raises(ValueError, match="missing from cohort1_samples.*'b'"):
        maf.compare_cohorts(maf, cohort1_samples=["a"], cohort2_samples=["a", "b"])
    with pytest.raises(TypeError, match="cohort2_samples must be a list"):
        maf.compare_cohorts(maf, cohort1_samples=["a", "b"], cohort2_samples="ab")
    with pytest.raises(ValueError, match="at least one sample"):
        maf.compare_cohorts(maf, cohort1_samples=[], cohort2_samples=["a", "b"])
    result = maf.compare_cohorts(
        maf, cohort1_samples=["a", "b", "b", "c"], cohort2_samples=["a", "b"]
    )
    assert result["Cohort1_denominator"].eq(3).all()  # repeated IDs count once


def test_confidence_intervals_with_zero_cells():
    samples = [f"s{i}" for i in range(10)]
    first = _cohort(samples, {"ONLY1": 5, "BOTH": 8, "ALL": 10}, 10)
    second = _cohort(samples, {"ONLY2": 5, "BOTH": 2, "ALL": 10}, 10)
    result = first.compare_cohorts(
        second, cohort1_samples=samples, cohort2_samples=samples
    ).set_index("gene")
    assert not result[["ci_low", "ci_high"]].isna().any().any()

    # Woolf: log(16) +/- 1.96 * sqrt(1/8 + 1/2 + 1/2 + 1/8)
    margin = 1.959964 * np.sqrt(1.25)
    assert result.loc["BOTH", "ci_low"] == pytest.approx(16 * np.exp(-margin))
    assert result.loc["BOTH", "ci_high"] == pytest.approx(16 * np.exp(margin))

    # Haldane-Anscombe: (5.5 * 10.5) / (5.5 * 0.5) = 21
    margin = 1.959964 * np.sqrt(1 / 5.5 + 1 / 5.5 + 1 / 0.5 + 1 / 10.5)
    assert result.loc["ONLY1", "odds_ratio"] == np.inf
    assert result.loc["ONLY1", "ci_low"] == pytest.approx(21 * np.exp(-margin))
    assert result.loc["ONLY1", "ci_high"] == np.inf
    assert result.loc["ONLY2", "odds_ratio"] == 0
    assert result.loc["ONLY2", "ci_low"] == 0
    assert result.loc["ONLY2", "ci_high"] == pytest.approx(np.exp(margin) / 21)

    # Mutated in every sample of both cohorts: the ratio is undefined.
    assert np.isnan(result.loc["ALL", "odds_ratio"])
    assert result.loc["ALL", ["ci_low", "ci_high"]].tolist() == [0, np.inf]
