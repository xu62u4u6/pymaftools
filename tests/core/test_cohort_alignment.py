"""Cohort sample alignment, subsetting and HDF5 round trips (issue #108)."""

import numpy as np
import pandas as pd
import pytest

from pymaftools import CopyNumberVariationTable, ExpressionTable
from pymaftools.core.Cohort import Cohort
from pymaftools.core.PivotTable import PivotTable
from pymaftools.core.SmallVariationTable import SmallVariationTable

SAMPLES = ["S3", "S1", "S2"]


def _table(samples, table_cls=PivotTable):
    """One gene whose value is the sample number, so misalignment is visible."""
    return table_cls(
        pd.DataFrame(
            [[float(sample[1:]) for sample in samples]],
            index=["TP53"],
            columns=samples,
        )
    )


@pytest.fixture
def cohort():
    cohort = Cohort("c", "demo")
    cohort.add_table(_table(SAMPLES), "CNV")
    return cohort


def test_shuffled_metadata_is_aligned_by_sample_id(cohort):
    clinical = pd.DataFrame({"age": [1, 2, 3]}, index=["S1", "S2", "S3"])
    cohort.add_sample_metadata(clinical, source="clinical")
    assert cohort.sample_metadata.index.tolist() == SAMPLES
    assert cohort.sample_metadata["age"].tolist() == [3, 1, 2]
    assert cohort.CNV.sample_metadata["age"].tolist() == [3, 1, 2]


def test_shuffled_shared_columns_compare_by_sample_id(cohort):
    clinical = pd.DataFrame({"age": [1, 2, 3]}, index=["S1", "S2", "S3"])
    cohort.add_sample_metadata(clinical)
    cohort.add_sample_metadata(clinical.iloc[::-1].assign(sex="F"))
    assert cohort.sample_metadata.columns.tolist() == ["age", "sex"]
    with pytest.raises(ValueError, match="conflicting values"):
        cohort.add_sample_metadata(clinical.assign(age=[3, 2, 1]))


def test_metadata_column_order_is_insertion_order(cohort):
    first = [f"z{i}" for i in range(20, 0, -1)]
    second = [f"a{i}" for i in range(20)]
    for columns in (first, second):
        cohort.add_sample_metadata(pd.DataFrame(0, index=SAMPLES, columns=columns))
    assert cohort.sample_metadata.columns.tolist() == first + second


def test_mismatched_metadata_lists_ids_and_fix(cohort):
    clinical = pd.DataFrame({"age": [1, 2, 9]}, index=["S1", "S2", "S9"])
    with pytest.raises(ValueError) as error:
        cohort.add_sample_metadata(clinical, source="clinical")
    message = str(error.value)
    assert "missing=['S3'], extra=['S9']" in message
    assert "metadata.reindex(cohort.sample_IDs)" in message

    cohort.add_sample_metadata(clinical.reindex(cohort.sample_IDs))
    assert np.isnan(cohort.sample_metadata.loc["S3", "age"])


def test_duplicate_metadata_ids_raise(cohort):
    clinical = pd.DataFrame({"age": [1, 2, 3, 4]}, index=["S1", "S2", "S3", "S3"])
    for target in (cohort, Cohort("empty")):
        with pytest.raises(ValueError, match=r"duplicate sample IDs: \['S3'\]"):
            target.add_sample_metadata(clinical)


def test_strict_join_error_gives_hints(cohort):
    with pytest.raises(ValueError, match="join='inner'") as error:
        cohort.add_table(_table(["S1", "S2", "S4"]), "RNA")
    assert "missing=['S3'], extra=['S4']" in str(error.value)
    assert "subset(samples=" in str(error.value)
    assert list(cohort.tables) == ["CNV"]


def test_long_id_lists_are_shortened_with_total(cohort):
    with pytest.raises(ValueError, match=r"\.\.\.\] \(50 in total\)"):
        cohort.add_table(_table([*SAMPLES, *(f"S{i}" for i in range(10, 60))]), "RNA")


def test_inner_join_leaves_out_extra_samples(cohort, recwarn):
    cohort.add_table(_table(["S4", "S1", "S2", "S3"]), "RNA", join="inner")
    assert cohort.sample_IDs.tolist() == SAMPLES
    assert cohort.RNA.loc["TP53"].tolist() == [3.0, 1.0, 2.0]
    assert not recwarn.list


def test_inner_join_shrinks_cohort_with_warning(cohort):
    cohort.add_sample_metadata(pd.DataFrame({"age": [3, 1, 2]}, index=SAMPLES))
    with pytest.warns(UserWarning, match=r"removed 1 sample.*'RNA'.*\['S1'\]"):
        cohort.add_table(_table(["S2", "S3", "S4"]), "RNA", join="inner")
    assert cohort.sample_IDs.tolist() == ["S3", "S2"]
    assert cohort.sample_metadata["age"].tolist() == [3, 2]
    for table in cohort.tables.values():
        assert table.loc["TP53"].tolist() == [3.0, 2.0]
        assert table.sample_metadata["age"].tolist() == [3, 2]


def test_inner_join_without_overlap_or_bad_join_raises(cohort):
    with pytest.raises(ValueError, match="shares no sample IDs"):
        cohort.add_table(_table(["S8", "S9"]), "RNA", join="inner")
    with pytest.raises(ValueError, match="join must be"):
        cohort.add_table(_table(SAMPLES), "RNA", join="outer")
    assert cohort.sample_IDs.tolist() == SAMPLES


def test_subset_without_samples_keeps_everything(cohort):
    subset = cohort.subset()
    assert subset.sample_IDs.tolist() == SAMPLES
    assert subset.CNV.shape == (1, 3)
    assert subset.CNV is not cohort.CNV
    assert cohort.subset(samples=[]).CNV.shape == (1, 0)


@pytest.mark.parametrize("columns", [{"age": [3, 1, 2], "sex": list("FMF")}, {}])
def test_metadata_only_cohort_h5_round_trip(tmp_path, columns):
    cohort = Cohort("clinical only")
    metadata = pd.DataFrame(columns, index=pd.Index(SAMPLES, name="sample_id"))
    cohort.add_sample_metadata(metadata)
    cohort.to_h5(tmp_path / "c.h5")
    loaded = Cohort.read_h5(tmp_path / "c.h5")
    assert loaded.tables == {}
    assert loaded.sample_IDs.tolist() == SAMPLES
    pd.testing.assert_frame_equal(
        loaded.sample_metadata, metadata, check_column_type=False
    )


def test_h5_is_quiet_unless_verbose(cohort, tmp_path, capsys):
    path = tmp_path / "c.h5"
    cohort.to_h5(path)
    Cohort.read_h5(path)
    assert capsys.readouterr().out == ""
    cohort.to_h5(path, verbose=True)
    Cohort.read_h5(path, verbose=True)
    assert capsys.readouterr().out.count("[Cohort]") == 2


def test_h5_without_cohort_metadata_key_still_loads(cohort, tmp_path):
    path = tmp_path / "old.h5"
    cohort.add_sample_metadata(pd.DataFrame({"age": [3, 1, 2]}, index=SAMPLES))
    cohort.to_h5(path)
    with pd.HDFStore(str(path)) as store:
        store.remove("cohort_sample_metadata")
    assert Cohort.read_h5(path).sample_metadata["age"].tolist() == [3, 1, 2]


def test_multiomics_tsv_workflow_counts_14_of_60(tmp_path):
    """Synthetic copy of the dogfood case: 14/60 mutated, shuffled, extras."""
    rng = np.random.default_rng(0)
    samples = [f"LUNG_{i:03d}" for i in range(1, 61)]
    mutated = set(samples[:14])
    values = pd.Series(range(60), index=samples, dtype=float)

    order = list(rng.permutation(samples))
    pd.DataFrame(
        [["Missense_Mutation" if s in mutated else False for s in order]]
        + [["Silent"] * 60],
        index=["CDKN2A", "TTN"],
        columns=order,
    ).to_csv(tmp_path / "mutation.tsv", sep="\t")
    order = list(rng.permutation([*samples, "EXTRA_001"]))
    pd.DataFrame([values.reindex(order, fill_value=-1)], index=["CDKN2A"]).to_csv(
        tmp_path / "expression.tsv", sep="\t"
    )
    clinical = pd.DataFrame({"number": values}).loc[rng.permutation(samples)]

    raw = pd.read_csv(tmp_path / "mutation.tsv", sep="\t", index_col=0)
    with pytest.warns(UserWarning, match="converted 46 text"):
        from_raw = SmallVariationTable(raw)
    mutations = SmallVariationTable.read_tsv(tmp_path / "mutation.tsv")
    pd.testing.assert_frame_equal(pd.DataFrame(from_raw), pd.DataFrame(mutations))
    assert mutations.to_binary_table().loc["CDKN2A"].sum() == 14

    cohort = Cohort("lung")
    cohort.add_table(mutations, "SNV")
    cohort.add_table(
        ExpressionTable.read_tsv(tmp_path / "expression.tsv"), "RNA", join="inner"
    )
    cohort.add_sample_metadata(clinical)
    gene = cohort.gene("CDKN2A")
    assert set(gene.index[gene["SNV"].ne(False)]) == mutated
    assert gene["RNA"].tolist() == cohort.sample_metadata["number"].tolist()
    assert gene["RNA"].tolist() == values.loc[gene.index].tolist()


def test_cnv_and_mutation_tables_keep_their_class_after_inner_join():
    cohort = Cohort("c")
    cohort.add_table(_table(SAMPLES, CopyNumberVariationTable), "CNV")
    with pytest.warns(UserWarning, match="removed 1 sample"):
        cohort.add_table(_table(["S1", "S2"], ExpressionTable), "RNA", join="inner")
    assert type(cohort.CNV) is CopyNumberVariationTable
    assert type(cohort.RNA) is ExpressionTable
