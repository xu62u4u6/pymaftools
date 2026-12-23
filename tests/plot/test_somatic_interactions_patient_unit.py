"""Several samples per patient in ``somatic_interactions`` (issue #93)."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF, ObservationMask, PivotTable, SampleManifest

GENES = ["GENE_A", "GENE_B", "GENE_C", "GENE_D"]


def _single_sample_table(patient_count: int = 60) -> PivotTable:
    """One sample per patient: four genes, a subtype and a mutation burden."""
    rng = np.random.default_rng(7)
    burden = rng.integers(10, 500, patient_count)
    rate = 0.15 + 0.6 * burden / 500
    values = rng.random((len(GENES), patient_count)) < rate
    table = PivotTable(
        values, index=GENES, columns=[f"P{i:02d}_a" for i in range(patient_count)]
    )
    table.sample_metadata["patient_id"] = [f"P{i:02d}" for i in range(patient_count)]
    table.sample_metadata["subtype"] = np.where(
        rng.random(patient_count) < 0.5, "LUAD", "LUSC"
    )
    table.sample_metadata["mutations_count"] = burden
    return table


def _with_copies(table: PivotTable, sample: str, copy_count: int) -> PivotTable:
    """``table`` plus ``copy_count`` identical samples of the same patient."""
    copies = {f"{sample}_copy{i}": sample for i in range(copy_count)}
    source = [*table.columns, *copies.values()]
    names = [*table.columns, *copies]
    copied = PivotTable(
        table.to_numpy()[:, table.columns.get_indexer(source)],
        index=table.index,
        columns=names,
    )
    copied.sample_metadata = table.sample_metadata.loc[source].set_axis(names)
    return copied


def _small_table(rows, patient_ids, genes=("G1", "G2")) -> PivotTable:
    samples = [f"S{i}" for i in range(len(patient_ids))]
    table = PivotTable(np.array(rows, dtype=bool), index=list(genes), columns=samples)
    table.sample_metadata["patient_id"] = patient_ids
    return table


def _manifest(table: PivotTable, patient_ids, eligible=True) -> SampleManifest:
    return SampleManifest(
        pd.DataFrame(
            {"patient_id": patient_ids, "eligible": eligible}, index=table.columns
        )
    )


def _quiet(table: PivotTable, **kwargs) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return table.somatic_interactions(**kwargs)


def _parameters(stats: pd.DataFrame) -> dict:
    return stats.attrs["pymaftools_provenance"]["parameters"]


def _assert_identical(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


STRATIFICATIONS = [
    pytest.param({}, id="fisher"),
    pytest.param({"burden_strata": 3}, id="burden"),
    pytest.param({"strata_col": "subtype"}, id="subtype"),
    pytest.param({"burden_strata": 3, "strata_col": "subtype"}, id="both"),
]


# --- default unit: warn, never change a number ------------------------------


def test_repeated_patients_warn_with_count_and_fixing_call():
    table = _with_copies(_single_sample_table(), "P03_a", 4)
    without_ids = table.copy()
    without_ids.sample_metadata = without_ids.sample_metadata.drop(columns="patient_id")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = without_ids.somatic_interactions(top=4)

    with pytest.warns(UserWarning, match="1 patient has several samples") as caught:
        stats = table.somatic_interactions(top=4)

    message = str(caught[0].message)
    assert "P03: 5" in message
    assert 'table.somatic_interactions(top=4, analysis_unit="patient")' in message
    assert caught[0].filename == __file__
    _assert_identical(stats, expected)


def test_repeated_patients_are_found_through_the_manifest():
    table = _single_sample_table()
    patient_ids = ["P00", "P00", "P01", "P01", *table.columns[4:]]
    # The manifest is the declared source, so it wins over sample_metadata.
    table = table.with_scientific_context(sample_manifest=_manifest(table, patient_ids))

    with pytest.warns(UserWarning, match="2 patients have several samples"):
        stats = table.somatic_interactions(top=4)

    assert _parameters(stats)["patient_id_source"] == "sample_manifest"


def test_heatmap_warns_about_repeated_patients_at_the_caller():
    table = _with_copies(_single_sample_table(), "P03_a", 4)

    with pytest.warns(UserWarning, match="several samples") as caught:
        fig, _ = table.plot.somatic_interactions(top=4)

    plt.close(fig)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("stratification", STRATIFICATIONS)
def test_one_sample_per_patient_is_identical_in_both_units_and_silent(stratification):
    table = _single_sample_table()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        by_sample = table.somatic_interactions(top=4, **stratification)
        by_patient = table.somatic_interactions(
            top=4, analysis_unit="patient", **stratification
        )

    _assert_identical(by_patient, by_sample)
    assert "analysis_unit" not in _parameters(by_sample)


def _barcode_table(barcodes) -> PivotTable:
    values = np.arange(2 * len(barcodes)).reshape(2, -1) % 3 == 0
    return PivotTable(values, index=["G1", "G2"], columns=barcodes)


def test_tcga_barcodes_of_one_patient_warn_and_show_how_to_set_patient_ids():
    barcodes = [f"TCGA-05-{i:04d}-01A" for i in range(12)] + ["TCGA-05-0003-02A"]
    table = _barcode_table(barcodes)

    with pytest.warns(UserWarning, match="1 patient has several samples") as caught:
        table.somatic_interactions(top=2)

    message = str(caught[0].message)
    assert "TCGA-05-0003: 2" in message
    assert 'table.sample_metadata["patient_id"] = table.columns.str[:12]' in message

    # The documented call fixes it.
    table.sample_metadata["patient_id"] = table.columns.str[:12]
    fixed = table.somatic_interactions(top=2, analysis_unit="patient")
    assert fixed.iloc[0]["jointly_observed"] == 12


def test_patient_guess_needs_every_column_to_be_a_barcode():
    barcodes = [f"TCGA-05-{i:04d}-01A" for i in range(12)] + ["TCGA-05-0003-02A"]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _barcode_table([*barcodes, "LOCAL-1"]).somatic_interactions(top=2)


# --- patient unit -----------------------------------------------------------


@pytest.mark.parametrize("burden_from_table", [False, True])
@pytest.mark.parametrize("stratification", STRATIFICATIONS)
def test_copied_samples_do_not_change_the_patient_unit(
    stratification, burden_from_table
):
    table = _single_sample_table()
    if burden_from_table:
        table.sample_metadata = table.sample_metadata.drop(columns="mutations_count")
    copied = _with_copies(table, "P03_a", 9)
    expected = _quiet(table, top=4, **stratification)

    actual = _quiet(copied, top=4, analysis_unit="patient", **stratification)

    _assert_identical(actual, expected)
    # The copies do matter when every sample counts as independent.
    assert not _quiet(copied, top=4)["p_value"].equals(expected["p_value"])


def test_gene_is_mutated_in_a_patient_if_any_sample_carries_it():
    # P1 carries G1 only in its first and G2 only in its second sample.
    table = _small_table(
        [[1, 0, 0, 1, 0], [0, 1, 0, 0, 0]], ["P1", "P1", "P2", "P3", "P4"]
    )

    row = _quiet(table, top=2, analysis_unit="patient").iloc[0]

    counts = ["both_mutated", "gene1_only", "gene2_only", "neither_mutated"]
    assert row[counts].tolist() == [1, 1, 0, 2]
    assert row["jointly_observed"] == 4


def test_top_genes_are_ranked_by_patient_count():
    # G1 has most mutated samples, but all of them come from patient P1.
    table = _small_table(
        [[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 0, 0]],
        ["P1", "P1", "P1", "P1", "P2", "P3", "P4"],
        genes=("G1", "G2", "G3"),
    )

    assert set(_quiet(table, top=2).iloc[0][["gene1", "gene2"]]) == {"G1", "G2"}
    by_patient = _quiet(table, top=2, analysis_unit="patient")
    assert by_patient.iloc[0][["gene1", "gene2"]].tolist() == ["G2", "G3"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, stats = table.plot.somatic_interactions(top=2, analysis_unit="patient")
    labels = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
    plt.close(fig)
    assert labels == ["G2", "G3"]
    _assert_identical(stats, by_patient)


def test_gene_is_observed_in_a_patient_if_any_sample_was_observed():
    table = _small_table(
        [[1, 0, 0, 0, 1], [0, 0, 0, 1, 0]], ["P1", "P1", "P2", "P2", "P3"]
    )
    observed = [
        [True, False, False, False, True],  # G1: P1 (one of two samples) and P3
        [False, True, True, True, True],  # G2: P1 (the other sample), P2 and P3
    ]
    table = table.with_scientific_context(
        observation_mask=ObservationMask(
            pd.DataFrame(observed, index=table.index, columns=table.columns)
        )
    )

    row = _quiet(table, top=2, analysis_unit="patient").iloc[0]

    # P2 was never observed for G1 and stays out of the pair's table.
    assert row["jointly_observed"] == 2
    assert row[["both_mutated", "gene1_only", "gene2_only"]].tolist() == [0, 2, 0]
    # No single sample was observed for both genes except S4.
    assert _quiet(table, top=2).iloc[0]["jointly_observed"] == 1


def test_patient_burden_is_the_maximum_of_the_samples():
    from pymaftools.plot.wes import _interaction_strata

    table = _small_table(
        [[1, 0, 1, 0, 1], [0, 1, 1, 0, 0]], ["P1", "P1", "P2", "P3", "P4"]
    )
    # Maximum: P1 = 60 shares the lower stratum with P3. Sum: P1 = 110 would not.
    table.sample_metadata["mutations_count"] = [60, 50, 100, 10, 90]
    patients = pd.Index(["P1", "P2", "P3", "P4"])
    present = pd.DataFrame(True, index=table.index, columns=patients)
    patient_ids = table.sample_metadata["patient_id"]

    strata, source, _ = _interaction_strata(
        table, present, present, 2, None, patient_ids=patient_ids
    )

    assert source == "sample_metadata.mutations_count"
    assert strata["P1"] == strata["P3"] != strata["P2"] == strata["P4"]


def test_strata_that_differ_within_a_patient_raise_naming_the_patients():
    table = _with_copies(_single_sample_table(), "P03_a", 1)
    subtype = table.sample_metadata["subtype"]
    table.sample_metadata.loc["P03_a_copy0", "subtype"] = (
        "LUSC" if subtype["P03_a"] == "LUAD" else "LUAD"
    )

    with pytest.raises(ValueError, match="'subtype' differs.*1 patient.*P03"):
        table.somatic_interactions(top=4, strata_col="subtype", analysis_unit="patient")


def test_patient_strata_do_not_depend_on_sample_or_gene_order():
    table = _with_copies(_single_sample_table(), "P03_a", 3)
    # Give the copies their own calls and burdens so that order could matter.
    table.iloc[:, -3:] = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
    table.sample_metadata.loc[table.columns[-3:], "mutations_count"] = [5, 480, 90]
    arguments = {
        "top": 4,
        "burden_strata": 3,
        "strata_col": "subtype",
        "analysis_unit": "patient",
    }

    def by_unordered_pair(stats):
        pairs = [" ".join(sorted(p)) for p in zip(stats["gene1"], stats["gene2"])]
        columns = ["odds_ratio", "p_value", "both_mutated", "neither_mutated"]
        return stats[columns].set_axis(pairs).sort_index()

    expected = by_unordered_pair(_quiet(table, **arguments))
    rng = np.random.default_rng(0)
    for _ in range(5):
        shuffled = table.subset(
            features=list(rng.permutation(table.index)),
            samples=list(rng.permutation(table.columns)),
        )
        actual = by_unordered_pair(_quiet(shuffled, **arguments))
        pd.testing.assert_frame_equal(actual, expected)


def test_warnings_count_patients_in_the_patient_unit():
    table = _small_table([[1, 0] * 6, [0, 1, 1] * 4], [f"P{i // 2}" for i in range(12)])

    with pytest.warns(UserWarning) as caught:
        table.somatic_interactions(top=2, analysis_unit="patient")

    messages = [str(warning.message) for warning in caught]
    assert len(messages) == 1
    assert "only 6 patients" in messages[0]


# --- patient IDs ------------------------------------------------------------


def test_patient_unit_without_patient_ids_raises_and_shows_how_to_supply_them():
    # Barcodes are only a guess: they may warn but never define the unit.
    table = _barcode_table([f"TCGA-05-{i:04d}-01A" for i in range(12)])

    with pytest.raises(ValueError, match="needs patient IDs") as error:
        table.somatic_interactions(top=2, analysis_unit="patient")

    message = str(error.value)
    assert 'table.sample_metadata["patient_id"]' in message
    assert "SampleManifest" in message


@pytest.mark.parametrize("missing", [None, np.nan, "", " "])
def test_missing_patient_ids_raise_naming_the_samples(missing):
    table = _small_table([[1, 0, 1], [0, 1, 1]], ["P1", "P2", missing])

    with pytest.raises(ValueError, match="missing for 1 sample.*S2"):
        table.somatic_interactions(top=2, analysis_unit="patient")


def test_categorical_patient_ids_do_not_add_absent_patients():
    table = _small_table([[1, 0, 1, 0], [0, 1, 1, 0]], ["P1", "P1", "P2", "P3"])
    table.sample_metadata["patient_id"] = pd.Categorical(
        ["P1", "P1", "P2", "P3"], categories=["P0", "P1", "P2", "P3", "P9"]
    )

    row = _quiet(table, top=2, analysis_unit="patient").iloc[0]

    assert row["jointly_observed"] == 3


def test_unknown_analysis_unit_raises_with_valid_options():
    with pytest.raises(ValueError, match="'sample' or 'patient', got 'case'"):
        _single_sample_table().somatic_interactions(top=2, analysis_unit="case")


def test_ineligible_samples_are_rejected_as_everywhere_else():
    table = _small_table([[1, 0, 1], [0, 1, 1]], ["P1", "P1", "P2"])
    table.sample_manifest = _manifest(
        table, ["P1", "P1", "P2"], eligible=[True, False, True]
    )

    with pytest.raises(ValueError, match="outside the eligible"):
        table.somatic_interactions(top=2, analysis_unit="patient")


# --- provenance and delegating tables ---------------------------------------


def test_unit_and_patient_count_are_recorded_in_the_provenance():
    table = _with_copies(_single_sample_table(), "P03_a", 4)

    by_patient = _parameters(_quiet(table, top=4, analysis_unit="patient"))
    by_sample = _parameters(_quiet(table, top=4))

    shared = {
        "top": 4,
        "alpha": 0.05,
        "patient_id_source": "sample_metadata.patient_id",
        "sample_count": 64,
        "patient_count": 60,
    }
    assert by_patient == {**shared, "analysis_unit": "patient"}
    assert by_sample == {**shared, "analysis_unit": "sample"}


def test_class_count_table_supports_the_patient_unit():
    events = pd.DataFrame(
        {
            "Hugo_Symbol": ["G1", "G2", "G1", "G2", "G1"],
            "Chromosome": "chr1",
            "Start_Position": range(5),
            "End_Position": range(5),
            "Reference_Allele": "C",
            "Tumor_Seq_Allele2": "T",
            "Variant_Classification": "Missense_Mutation",
            "Variant_Type": "SNP",
            "sample_ID": ["S1", "S2", "S3", "S4", "S5"],
        }
    )
    counts = MAF(events).to_variant_class_counts()
    counts.sample_metadata["patient_id"] = ["P1", "P1", "P2", "P3", "P4"]

    stats = _quiet(counts, top=2, analysis_unit="patient")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, plot_stats = counts.plot.somatic_interactions(
            top=2, analysis_unit="patient"
        )

    plt.close(fig)
    assert stats.iloc[0]["both_mutated"] == 1
    assert stats.iloc[0]["jointly_observed"] == 4
    _assert_identical(plot_stats, stats)
