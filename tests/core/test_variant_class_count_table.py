"""VariantClassCountTable: typed subclass, query API, guardrails, persistence.

Plan and contracts: notes/variant_class_count_table/ (spec.json,
method_guardrails.json). Codes are bit-packed per-class counts, so every
operation that would read them as numbers must fail loud with a fix hint.
"""

import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import pymaftools
from pymaftools import (
    MAF,
    Cohort,
    ObservationMask,
    PivotTable,
    SampleManifest,
    SmallVariationTable,
    VariantClassCountTable,
    load_example_maf,
)
from pymaftools.core import class_counts

BIT_63 = np.uint64(1) << np.uint64(63)


def _maf(rows):
    """rows: (gene, sample, variant_class) tuples, one event each."""
    genes, samples, classes = zip(*rows)
    n = len(rows)
    return MAF(
        pd.DataFrame(
            {
                "Hugo_Symbol": genes,
                "Chromosome": ["chr1"] * n,
                "Start_Position": range(100, 100 + n),
                "End_Position": range(100, 100 + n),
                "Reference_Allele": ["C"] * n,
                "Tumor_Seq_Allele1": ["C"] * n,
                "Tumor_Seq_Allele2": ["T"] * n,
                "Variant_Classification": classes,
                "Variant_Type": ["SNP"] * n,
                "Tumor_Sample_Barcode": samples,
                "sample_ID": samples,
            }
        )
    )


@pytest.fixture(scope="module")
def example_maf():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_example_maf().filter_maf(MAF.nonsynonymous_types)


@pytest.fixture
def tables(example_maf):
    """(encoded, legacy) tables built from the same MAF, with groups attached."""
    groups = pd.Series(
        ["A", "A", "A", "B", "B", "B"], index=None, name="group", dtype=object
    )
    encoded = example_maf.to_variant_class_counts()
    legacy = example_maf.to_gene_table()
    groups.index = encoded.columns
    return encoded.add_sample_metadata(groups), legacy.add_sample_metadata(groups)


def _partial_mask(table) -> ObservationMask:
    """Every event observed; a deterministic slice of wild-type cells is not."""
    present = pd.DataFrame(table.to_binary_table()).astype(bool)
    unobserved = pd.DataFrame(
        np.arange(present.size).reshape(present.shape) % 7 == 0,
        index=present.index,
        columns=present.columns,
    )
    return ObservationMask(present | ~unobserved)


@pytest.fixture
def masked_tables(tables):
    encoded, legacy = tables
    mask = _partial_mask(legacy)
    return (
        encoded.with_scientific_context(observation_mask=mask),
        legacy.with_scientific_context(observation_mask=mask),
    )


def _small_table(samples=("s1", "s2"), genes=("TP53", "KRAS")):
    values = np.arange(1, len(genes) * len(samples) + 1, dtype=np.uint64).reshape(
        len(genes), len(samples)
    )
    values[0, 0] |= BIT_63  # a code that float64 cannot hold exactly
    return VariantClassCountTable(
        pd.DataFrame(values, index=list(genes), columns=list(samples))
    )


# --- T1-1: subclass, construction, metadata carry ---------------------------


def test_registered_and_exported():
    assert PivotTable._subclass_registry["VariantClassCountTable"] is (
        VariantClassCountTable
    )
    assert pymaftools.VariantClassCountTable is VariantClassCountTable
    assert "VariantClassCountTable" in pymaftools.__all__


@pytest.mark.parametrize(
    "values, error",
    [
        (pd.DataFrame({"s1": [1.0, 2.0]}), TypeError),
        (pd.DataFrame({"s1": ["Missense_Mutation", "x"]}), TypeError),
        (pd.DataFrame({"s1": [True, False]}), TypeError),
        (pd.DataFrame({"s1": pd.array([1, None], dtype="Int64")}), ValueError),
        (pd.DataFrame({"s1": [1, -1]}), ValueError),
    ],
)
def test_constructor_rejects_values_that_are_not_codes(values, error):
    with pytest.raises(error, match="VariantClassCountTable"):
        VariantClassCountTable(values)


def test_constructor_coerces_non_negative_integers_to_uint64():
    table = VariantClassCountTable(pd.DataFrame({"s1": [0, 3]}, index=["A", "B"]))

    assert (table.dtypes == np.uint64).all()
    assert table.class_slots == class_counts.CLASS_SLOTS
    assert table.encoding_version == "bit_sliced_2bit_v1"


@pytest.mark.parametrize(
    "operation",
    [
        lambda t: t.copy(),
        lambda t: t.subset(features=list(t.index[:5]), samples=list(t.columns[:3])),
        lambda t: t.head(5),
        lambda t: t.tail(5),
        lambda t: t.order("group", ["B", "A"]),
        lambda t: t.with_scientific_context(
            observation_mask=ObservationMask.fully_observed(t)
        ),
        lambda t: t.rename_index_and_columns(),
        lambda t: t.add_feature_metadata(pd.Series(1, index=t.index, name="x")),
        lambda t: t.iloc[:4, :2],
        lambda t: t.loc[t.index[:4]],
        lambda t: t[t.columns[:2]],
    ],
)
def test_structural_ops_keep_type_dtype_and_slots(tables, operation):
    encoded, _ = tables
    encoded.class_slots = ("sentinel",) + encoded.class_slots[1:]

    result = operation(encoded)

    assert type(result) is VariantClassCountTable
    assert (result.dtypes == np.uint64).all()
    assert result.class_slots == encoded.class_slots
    assert result.attrs.get("pymaftools_inputs") == encoded.attrs.get(
        "pymaftools_inputs"
    )


def test_two_truncating_classes_survive_multi_hit():
    maf = _maf(
        [
            ("TP53", "s1", "Nonsense_Mutation"),
            ("TP53", "s1", "Frame_Shift_Del"),
            ("TTN", "s1", "Missense_Mutation"),
            ("TTN", "s1", "Missense_Mutation"),
            ("TTN", "s2", "Splice_Region"),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = maf.to_variant_class_counts()

    assert table.decode_cell("TP53", "s1") == {
        "Nonsense_Mutation": 1,
        "Frame_Shift_Del": 1,
    }
    assert table.decode_cell("TP53", "s2") == {}
    assert table.hit_count(table.TRUNCATING_CLASSES).loc["TP53", "s1"] == 2
    assert table.hit_count().loc["TTN", "s1"] == 2
    assert table.class_count("Missense_Mutation").loc["TTN", "s1"] == 2
    assert table.has_truncating().loc["TP53", "s1"]
    assert not table.has_truncating().loc["TTN", "s1"]
    assert not table.has_truncating().loc["TTN", "s2"]  # Splice_Region excluded
    assert table.has_class("Splice_Region").loc["TTN", "s2"]


def test_queries_return_aligned_pivot_tables_with_context(masked_tables):
    encoded, _ = masked_tables
    manifest = SampleManifest(
        pd.DataFrame(
            {"patient_id": list(encoded.columns), "eligible": True},
            index=encoded.columns,
        )
    )
    encoded = encoded.with_scientific_context(
        sample_manifest=manifest, observation_mask=encoded.observation_mask
    )

    results = {
        "class_count": encoded.class_count("Missense_Mutation"),
        "hit_count": encoded.hit_count(),
        "has_class": encoded.has_class(["Missense_Mutation", "Nonsense_Mutation"]),
        "has_truncating": encoded.has_truncating(),
        "to_binary_table": encoded.to_binary_table(),
    }

    for name, result in results.items():
        assert type(result) is PivotTable, name
        assert result.index.equals(encoded.index), name
        assert result.columns.equals(encoded.columns), name
        pd.testing.assert_frame_equal(result.feature_metadata, encoded.feature_metadata)
        pd.testing.assert_frame_equal(result.sample_metadata, encoded.sample_metadata)
        pd.testing.assert_frame_equal(
            result.observation_mask.to_frame(), encoded.observation_mask.to_frame()
        )
        pd.testing.assert_frame_equal(
            result.sample_manifest.to_frame(), encoded.sample_manifest.to_frame()
        )
        assert result.attrs["pymaftools_inputs"] == encoded.attrs["pymaftools_inputs"]
    assert (results["class_count"].dtypes == np.int64).all()
    assert (results["hit_count"].dtypes == np.int64).all()
    assert (results["has_class"].dtypes == np.bool_).all()
    # Returned tables are ordinary numbers: summing them is allowed.
    assert int(results["hit_count"].sum().sum()) > 0


def test_query_errors_list_valid_classes(tables):
    encoded, _ = tables
    with pytest.raises(KeyError, match="Valid classes"):
        encoded.class_count("Missense")
    with pytest.raises(KeyError, match="Valid classes"):
        encoded.has_class(["Missense_Mutation", "Truncating"])
    with pytest.raises(ValueError, match="classes is empty"):
        encoded.hit_count([])


def test_summary_table_matches_legacy_gene_table(tables):
    encoded, legacy = tables

    summary = encoded.to_summary_table()

    assert type(summary) is SmallVariationTable
    pd.testing.assert_frame_equal(
        pd.DataFrame(summary), pd.DataFrame(legacy), check_dtype=False
    )
    pd.testing.assert_frame_equal(summary.sample_metadata, encoded.sample_metadata)


def test_info_and_repr_announce_bit_packed_codes(tables):
    encoded, _ = tables

    for text in (encoded.info(), repr(encoded)):
        assert "VariantClassCountTable" in text
        assert "bit-packed per-class variant counts, not raw integers" in text
        assert "bit_sliced_2bit_v1" in text
        assert ".decode_cell()" in text


# --- T2-1: binary semantics, reindex, merge, downstream parity ---------------


def test_to_binary_table_matches_legacy_cell_for_cell(tables):
    encoded, legacy = tables

    pd.testing.assert_frame_equal(
        pd.DataFrame(encoded.to_binary_table()),
        pd.DataFrame(legacy.to_binary_table()),
    )


def test_to_binary_table_threshold_points_to_count_queries(tables):
    encoded, _ = tables
    with pytest.raises(ValueError, match=r"hit_count\(classes\) >= 2"):
        encoded.to_binary_table(threshold=1)


def test_reindex_fills_zero_keeps_uint64_and_marks_new_cells_unobserved():
    table = _small_table().with_scientific_context(
        observation_mask=ObservationMask.fully_observed(_small_table())
    )

    result = table.reindex(index=["TP53", "KRAS", "EGFR"], columns=["s1", "s2", "s3"])

    assert type(result) is VariantClassCountTable
    assert (result.dtypes == np.uint64).all()
    assert result.loc["TP53", "s1"] == table.loc["TP53", "s1"]  # bit 63 intact
    assert result.loc["EGFR"].eq(0).all() and result["s3"].eq(0).all().all()
    mask = result.observation_mask.to_frame()
    assert not mask.loc["EGFR"].any() and not mask["s3"].any()
    assert mask.loc[["TP53", "KRAS"], ["s1", "s2"]].all().all()


@pytest.mark.parametrize("fill_value", [np.nan, None, 1, -1, 0.5, True, "0"])
def test_reindex_rejects_any_fill_value_but_zero(fill_value):
    with pytest.raises(ValueError, match="fill_value"):
        _small_table().reindex(index=["TP53", "EGFR"], fill_value=fill_value)


def test_merge_keeps_exact_uint64_codes_and_masks():
    left = _small_table(samples=("s1", "s2"), genes=("TP53", "KRAS"))
    right = _small_table(samples=("s3",), genes=("EGFR", "TP53"))
    left = left.with_scientific_context(
        observation_mask=ObservationMask.fully_observed(left)
    )
    right = right.with_scientific_context(
        observation_mask=ObservationMask.fully_observed(right)
    )

    merged = VariantClassCountTable.merge([left, right])

    assert type(merged) is VariantClassCountTable
    assert (merged.dtypes == np.uint64).all()
    assert list(merged.index) == ["TP53", "KRAS", "EGFR"]
    assert merged.loc["TP53", "s1"] == left.loc["TP53", "s1"]
    assert merged.loc["EGFR", "s3"] == right.loc["EGFR", "s3"]
    assert merged.loc["EGFR", "s3"] & BIT_63  # right's bit-63 code survives
    assert merged.loc["EGFR", "s1"] == 0
    mask = merged.observation_mask.to_frame()
    assert not mask.loc["EGFR", "s1"] and not mask.loc["KRAS", "s3"]

    inner = VariantClassCountTable.merge([left, right], join="inner")
    assert list(inner.index) == ["TP53"] and (inner.dtypes == np.uint64).all()


def test_merge_rejects_mixed_types_slots_and_nan_fill(tables):
    encoded, legacy = tables
    other = _small_table(samples=("x1",))

    with pytest.raises(TypeError, match="SmallVariationTable"):
        VariantClassCountTable.merge([encoded, legacy])
    with pytest.raises(TypeError, match=r"VariantClassCountTable\.merge"):
        PivotTable.merge([encoded, other])
    with pytest.raises(ValueError, match="fill_value"):
        VariantClassCountTable.merge([encoded, other], fill_value=np.nan)
    other.class_slots = tuple(reversed(other.class_slots))
    with pytest.raises(ValueError, match="class_slots"):
        VariantClassCountTable.merge([encoded, other])


def test_plain_pivot_merge_is_unchanged():
    left = PivotTable(pd.DataFrame({"s1": [1, 2]}, index=["A", "B"]))
    right = PivotTable(pd.DataFrame({"s2": [3]}, index=["C"]))

    merged = PivotTable.merge([left, right])

    assert list(merged.index) == ["A", "B", "C"]
    assert (merged.dtypes == np.float64).all()  # NaN gaps, as before
    assert np.isnan(merged.loc["C", "s1"])


def _quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


_PARITY_CASES = {
    "calculate_feature_frequency": lambda t: t.calculate_feature_frequency(),
    "add_freq": lambda t: t.add_freq(group_col="group").feature_metadata,
    "add_mutation_density": lambda t: (
        t.add_feature_metadata(pd.Series(1500.0, index=t.index, name="cds_length"))
        .add_mutation_density()
        .feature_metadata
    ),
    "filter_by_freq": lambda t: list(t.add_freq().filter_by_freq(0.3).index),
    "sort_samples_by_mutations": lambda t: list(
        t.sort_samples_by_mutations(top=20).columns
    ),
    "sort_samples_by_group": lambda t: list(
        t.sort_samples_by_group("group", ["B", "A"], top=20).columns
    ),
    "to_cooccur_matrix": lambda t: pd.DataFrame(t.to_cooccur_matrix()),
    "somatic_interactions": lambda t: t.somatic_interactions(top=10),
    "mutation_enrichment_test": lambda t: t.mutation_enrichment_test(
        "group", "A", "B", minimum_mutations=1
    ),
}


def _assert_same(actual, expected):
    if isinstance(actual, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    elif isinstance(actual, pd.Series):
        pd.testing.assert_series_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize("name", sorted(_PARITY_CASES))
@pytest.mark.parametrize("masked", [False, True], ids=["no_mask", "mask"])
def test_binary_downstream_matches_legacy_table(name, masked, tables, masked_tables):
    encoded, legacy = masked_tables if masked else tables
    call = _PARITY_CASES[name]

    _assert_same(_quiet(lambda: call(encoded)), _quiet(lambda: call(legacy)))


def test_mask_marking_an_event_unobserved_fails_loud(tables):
    encoded, _ = tables
    frame = pd.DataFrame(True, index=encoded.index, columns=encoded.columns)
    gene, sample = encoded.to_binary_table().stack().loc[lambda s: s].index[0]
    frame.loc[gene, sample] = False

    table = encoded.with_scientific_context(observation_mask=ObservationMask(frame))

    with pytest.raises(ValueError, match="unobserved"):
        table.calculate_feature_frequency()


# --- T2-2: fail-loud guards ---------------------------------------------------

_BLOCKED_CALLS = {
    "filter_by_variance": (
        lambda t: t.filter_by_variance(quantile=0.5),
        "filter_by_freq",
    ),
    "filter_by_statistical_test": (
        lambda t: t.filter_by_statistical_test("group"),
        "mutation_enrichment_test",
    ),
    "compute_similarity": (
        lambda t: t.compute_similarity("jaccard"),
        r"to_binary_table\(\)\.compute_similarity",
    ),
    "to_hierarchical_clustering": (
        lambda t: t.to_hierarchical_clustering(),
        r"to_binary_table\(\)\.to_hierarchical_clustering",
    ),
    "to_anndata": (lambda t: t.to_anndata(), r"to_binary_table\(\)\.to_anndata"),
    "sum": (lambda t: t.sum(), r"to_binary_table\(\)\.sum"),
    "mean": (lambda t: t.mean(axis=1), "calculate_feature_frequency"),
    "std": (lambda t: t.std(), r"hit_count\(\)\.std"),
    "var": (lambda t: t.var(), r"hit_count\(\)\.var"),
    "median": (lambda t: t.median(), r"hit_count\(\)\.median"),
    "min": (lambda t: t.min(), r"hit_count\(\)\.min"),
    "max": (lambda t: t.max(), r"hit_count\(\)\.max"),
    "corr": (lambda t: t.corr(), "somatic_interactions"),
    "cov": (lambda t: t.cov(), r"hit_count\(\)\.cov"),
    "cumsum": (lambda t: t.cumsum(), r"hit_count\(\)\.cumsum"),
    "describe": (lambda t: t.describe(), r"hit_count\(\)\.describe"),
    "np.sum": (lambda t: np.sum(t), r"to_binary_table\(\)\.sum"),
    "pca": (lambda t: t.pca(), r"pca\(to_binary=True\)"),
}


@pytest.mark.parametrize("name", sorted(_BLOCKED_CALLS))
def test_numeric_operations_fail_loud_with_fix_hint(tables, name):
    encoded, _ = tables
    call, hint = _BLOCKED_CALLS[name]

    with pytest.raises(TypeError, match="bit-packed per-class variant counts") as info:
        call(encoded)
    assert re.search(hint, str(info.value)), str(info.value)


_ARITHMETIC = {
    "+": lambda t: t + 1,
    "radd": lambda t: 1 + t,
    "-": lambda t: t - 1,
    "rsub": lambda t: 5 - t,
    "*": lambda t: t * 2,
    "rmul": lambda t: 2 * t,
    "/": lambda t: t / 2,
    "rtruediv": lambda t: 2 / t,
    "//": lambda t: t // 2,
    "%": lambda t: t % 2,
    "**": lambda t: t**2,
    "@": lambda t: t @ t.T,
    "table+table": lambda t: t + t,
    "add()": lambda t: t.add(1),
    "sub()": lambda t: t.sub(t),
    "mul()": lambda t: t.mul(2),
    "div()": lambda t: t.div(2),
}


@pytest.mark.parametrize("name", sorted(_ARITHMETIC))
def test_arithmetic_fails_loud(tables, name):
    encoded, _ = tables
    with pytest.raises(TypeError, match=r"hit_count\(\.\.\.\)"):
        _ARITHMETIC[name](encoded)


def test_inplace_arithmetic_fails_loud(tables):
    encoded, _ = tables
    with pytest.raises(TypeError, match="bit-packed"):
        encoded += 1


def test_sqlite_is_blocked_with_h5_hint(tables, tmp_path):
    encoded, _ = tables
    with pytest.raises(NotImplementedError, match=r"to_h5\(path\)"):
        encoded.to_sqlite(str(tmp_path / "x.db"))
    with pytest.raises(NotImplementedError, match="read_h5"):
        VariantClassCountTable.read_sqlite(str(tmp_path / "x.db"))
    assert not (tmp_path / "x.db").exists()


def test_pca_on_presence_matches_binary_table(tables):
    encoded, legacy = tables

    encoded_pcs, encoded_var, _ = encoded.pca(to_binary=True)
    legacy_pcs, legacy_var, _ = legacy.pca(to_binary=True)

    pd.testing.assert_frame_equal(encoded_pcs, legacy_pcs)
    np.testing.assert_allclose(encoded_var, legacy_var)


def test_guards_do_not_break_pandas_internals(tables, tmp_path):
    encoded, _ = tables
    first_gene, first_sample = encoded.index[0], encoded.columns[0]

    assert "VariantClassCountTable" in repr(encoded)
    assert isinstance(encoded._repr_html_(), str)
    assert encoded.copy().equals(encoded)
    pd.testing.assert_frame_equal(encoded.copy(), encoded)
    assert encoded.loc[first_gene, first_sample] == encoded.iloc[0, 0]
    assert encoded.at[first_gene, first_sample] == encoded.iat[0, 0]

    eq_zero, ne_zero = encoded == 0, encoded != 0
    for result in (eq_zero, ne_zero):
        assert type(result) is PivotTable
        assert (result.dtypes == np.bool_).all()
    assert int(ne_zero.sum().sum()) == int(np.count_nonzero(encoded.to_numpy()))
    assert (eq_zero ^ ne_zero).all().all()
    assert type(encoded.isna()) is PivotTable
    assert not encoded.isna().any().any()
    assert type(encoded.astype(np.int64)) is PivotTable

    restored = pickle.loads(pickle.dumps(encoded))
    assert type(restored) is VariantClassCountTable
    assert restored.class_slots == encoded.class_slots
    pd.testing.assert_frame_equal(restored, encoded)


# --- T3-1: direct builder ------------------------------------------------------


def test_builder_does_not_build_the_string_table(example_maf, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("to_variant_class_counts() called to_gene_table()")

    monkeypatch.setattr(MAF, "to_gene_table", forbidden)

    assert type(example_maf.to_variant_class_counts()) is VariantClassCountTable


def test_prototype_name_is_gone():
    assert not hasattr(MAF, "to_gene_class_table")


def _assert_matches_gene_table(encoded, legacy):
    assert encoded.index.equals(legacy.index)
    assert encoded.columns.equals(legacy.columns)
    assert encoded.index.name == legacy.index.name
    assert encoded.columns.name == legacy.columns.name
    pd.testing.assert_frame_equal(encoded.feature_metadata, legacy.feature_metadata)
    pd.testing.assert_frame_equal(encoded.sample_metadata, legacy.sample_metadata)
    pd.testing.assert_frame_equal(
        pd.DataFrame(encoded != 0), pd.DataFrame(legacy.to_binary_table())
    )
    assert encoded.attrs == legacy.attrs
    for attr in ("sample_manifest", "observation_mask"):
        expected = getattr(legacy, attr)
        actual = getattr(encoded, attr)
        if expected is None:
            assert actual is None
        else:
            pd.testing.assert_frame_equal(actual.to_frame(), expected.to_frame())


def test_builder_matches_gene_table(example_maf):
    _assert_matches_gene_table(
        example_maf.to_variant_class_counts(), example_maf.to_gene_table()
    )


def test_builder_matches_gene_table_with_sample_universe(example_maf):
    universe = [*example_maf["sample_ID"].unique(), "zero_event_sample"]

    encoded = example_maf.to_variant_class_counts(samples=universe)

    _assert_matches_gene_table(encoded, example_maf.to_gene_table(samples=universe))
    assert encoded["zero_event_sample"].eq(0).all().all()
    assert (encoded.dtypes == np.uint64).all()


def test_builder_matches_gene_table_with_manifest(example_maf):
    samples = list(example_maf["sample_ID"].unique())
    manifest = SampleManifest(
        pd.DataFrame(
            {
                "patient_id": [*samples, "P_extra", "P_excluded"],
                "eligible": [True] * len(samples) + [True, False],
            },
            index=[*samples, "S_extra", "S_excluded"],
        )
    )

    encoded = example_maf.to_variant_class_counts(manifest)

    _assert_matches_gene_table(encoded, example_maf.to_gene_table(manifest))
    assert "S_excluded" not in encoded.columns
    assert encoded["S_extra"].eq(0).all().all()


def _warning_messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


def test_builder_emits_the_gene_table_warnings():
    maf = _maf(
        [
            ("TP53", "s1", "Missense_Mutation"),
            ("TTN", "s1", "Silent"),
            (None, "s2", "Missense_Mutation"),
        ]
    )

    legacy = _warning_messages(maf.to_gene_table)
    encoded = _warning_messages(maf.to_variant_class_counts)

    assert [m.replace("to_gene_table()", "BUILDER") for m in legacy] == [
        m.replace("to_variant_class_counts()", "BUILDER") for m in encoded
    ]
    assert len(legacy) == 3  # non-nonsynonymous, blank gene, sample kept


def test_builder_warning_points_at_the_caller():
    maf = _maf([("TP53", "s1", "Silent")])
    with pytest.warns(UserWarning, match="non-nonsynonymous") as caught:
        maf.to_variant_class_counts()
    assert caught[0].filename == __file__


def test_builder_validates_sample_universe_like_gene_table():
    maf = _maf([("TP53", "s1", "Missense_Mutation")])
    with pytest.raises(ValueError, match="missing from samples"):
        maf.to_variant_class_counts(samples=["s2"])
    with pytest.raises(ValueError, match="either sample_manifest or samples"):
        maf.to_variant_class_counts(
            SampleManifest(
                pd.DataFrame({"patient_id": ["P"], "eligible": [True]}, index=["s1"])
            ),
            samples=["s1"],
        )


# --- T3-2: persistence ------------------------------------------------------------


def _context_table(table):
    manifest = SampleManifest(
        pd.DataFrame(
            {"patient_id": list(table.columns), "eligible": True}, index=table.columns
        )
    )
    return table.with_scientific_context(
        sample_manifest=manifest, observation_mask=_partial_mask(table)
    )


@pytest.mark.parametrize("reader", [PivotTable, VariantClassCountTable])
def test_h5_round_trip_restores_codes_schema_and_context(tmp_path, reader):
    table = _context_table(_small_table(samples=("s1", "s2", "s3")))
    path = tmp_path / "codes.h5"

    table.to_h5(path)
    restored = reader.read_h5(path)

    assert type(restored) is VariantClassCountTable
    assert (restored.dtypes == np.uint64).all()
    pd.testing.assert_frame_equal(
        pd.DataFrame(restored), pd.DataFrame(table), check_names=False
    )
    assert restored.loc["TP53", "s1"] & BIT_63
    assert restored.class_slots == class_counts.CLASS_SLOTS
    pd.testing.assert_frame_equal(
        restored.observation_mask.to_frame(),
        table.observation_mask.to_frame(),
        check_names=False,
    )
    pd.testing.assert_frame_equal(
        restored.sample_manifest.to_frame(), table.sample_manifest.to_frame()
    )
    with pd.HDFStore(str(path), mode="r") as store:
        meta = store.get("table_metadata").iloc[0]
    assert meta["class_name"] == "VariantClassCountTable"
    assert meta["encoding_version"] == "bit_sliced_2bit_v1"
    assert meta["class_slots_json"].startswith('["')


def _rewrite_table_metadata(path, **fields):
    with pd.HDFStore(str(path), mode="a") as store:
        meta = store.get("table_metadata")
        for key, value in fields.items():
            meta[key] = [value]
        store.put("table_metadata", meta)


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"encoding_version": "bit_sliced_2bit_v9"}, "encoding"),
        ({"class_slots_json": '["Missense_Mutation"]'}, "class_slots"),
        ({"class_slots_json": "not json"}, "class_slots"),
    ],
)
def test_h5_schema_mismatch_fails_loud(tmp_path, fields, match):
    path = tmp_path / "codes.h5"
    _small_table().to_h5(path)
    _rewrite_table_metadata(path, **fields)

    with pytest.raises(ValueError, match=match):
        PivotTable.read_h5(path)


def test_h5_missing_schema_fails_loud(tmp_path):
    path = tmp_path / "plain.h5"
    PivotTable(pd.DataFrame({"s1": [1]}, index=["TP53"])).to_h5(path)

    with pytest.raises(ValueError, match="encoding"):
        VariantClassCountTable.read_h5(path)


def test_h5_encoded_file_refuses_other_table_classes(tmp_path):
    path = tmp_path / "codes.h5"
    _small_table().to_h5(path)

    with pytest.raises(ValueError, match="VariantClassCountTable.read_h5"):
        SmallVariationTable.read_h5(path)


# The legacy string table and its object metadata make PyTables pickle; the
# encoded table itself is stored as uint64.
@pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning")
def test_cohort_h5_round_trip(tmp_path, tables):
    encoded, legacy = tables
    encoded = _context_table(encoded)
    cohort = Cohort("demo")
    cohort.add_table(legacy, "mutations")
    cohort.add_table(encoded, "class_counts")
    path = tmp_path / "cohort.h5"

    cohort.to_h5(str(path))
    restored = Cohort.read_h5(str(path)).tables["class_counts"]

    assert type(restored) is VariantClassCountTable
    assert (restored.dtypes == np.uint64).all()
    pd.testing.assert_frame_equal(
        pd.DataFrame(restored), pd.DataFrame(encoded), check_names=False
    )
    pd.testing.assert_frame_equal(
        restored.observation_mask.to_frame(),
        encoded.observation_mask.to_frame(),
        check_names=False,
    )
    assert type(Cohort.read_h5(str(path)).tables["mutations"]) is SmallVariationTable


@pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning")
def test_cohort_h5_schema_mismatch_fails_loud(tmp_path, tables):
    encoded, _ = tables
    cohort = Cohort("demo")
    cohort.add_table(encoded, "class_counts")
    path = tmp_path / "cohort.h5"
    cohort.to_h5(str(path))
    with pd.HDFStore(str(path), mode="a") as store:
        registry = store.get("table_registry")
        registry["class_slots_json"] = '["Silent"]'
        store.put("table_registry", registry)

    with pytest.raises(ValueError, match="class_slots"):
        Cohort.read_h5(str(path))


def test_cohort_sqlite_is_blocked(tmp_path, tables):
    encoded, _ = tables
    cohort = Cohort("demo")
    cohort.add_table(encoded, "class_counts")

    with pytest.raises(NotImplementedError, match="to_h5"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cohort.to_sqlite(str(tmp_path / "cohort.db"))
    assert not (tmp_path / "cohort.db").exists()


# --- .plot accessor: decode first, never draw raw codes ----------------------


def test_plot_oncoplot_draws_the_decoded_summary_table(tables):
    import matplotlib

    matplotlib.use("Agg")
    encoded, legacy = tables
    oncoplot = encoded.plot.oncoplot(figsize=(6, 4))
    # Same cells as the legacy string table: the figure is the legacy figure.
    pd.testing.assert_frame_equal(
        pd.DataFrame(oncoplot.pivot_table), pd.DataFrame(legacy), check_dtype=False
    )
    oncoplot.main().render()
    summary = oncoplot.summary()
    assert summary["decoded_from"]["via"] == "to_summary_table()"
    assert "Multi_Hit" in summary["decoded_from"]["lossy"]
    oncoplot.close()


def test_plot_somatic_interactions_matches_presence_table(tables):
    import matplotlib

    matplotlib.use("Agg")
    encoded, legacy = tables
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig, stats = encoded.plot.somatic_interactions(top=5)
        _, legacy_stats = legacy.plot.somatic_interactions(top=5)
    pd.testing.assert_frame_equal(
        pd.DataFrame(stats).reset_index(drop=True),
        pd.DataFrame(legacy_stats).reset_index(drop=True),
    )
    matplotlib.pyplot.close(fig)


@pytest.mark.parametrize("name", ["boxplot", "pca"])
def test_plot_without_faithful_decoding_names_the_conversion(tables, name):
    encoded, _ = tables
    with pytest.raises(TypeError, match=rf"to_binary_table\(\)\.plot\.{name}"):
        getattr(encoded.plot, name)


def test_plot_unknown_attribute_is_attribute_error(tables):
    encoded, _ = tables
    assert not hasattr(encoded.plot, "no_such_plot")
