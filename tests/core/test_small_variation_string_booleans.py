"""Text "False" cells must never count as mutations (issue #108)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymaftools import CopyNumberVariationTable, ExpressionTable
from pymaftools.core.Cohort import Cohort
from pymaftools.core.ObservationMask import ObservationMask
from pymaftools.core.PivotTable import PivotTable
from pymaftools.core.SmallVariationTable import SmallVariationTable

SAMPLES = ["S1", "S2", "S3", "S4"]


def _text_frame(false="False") -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Missense_Mutation", false, false, false],
            [false, false, "Nonsense_Mutation", "Multi_Hit"],
        ],
        index=["CDKN2A", "TP53"],
        columns=SAMPLES,
        dtype=object,
    )


@pytest.fixture
def mutation_tsv(tmp_path):
    path = tmp_path / "mutation.tsv"
    _text_frame().to_csv(path, sep="\t")
    return path


@pytest.mark.parametrize("false", ["False", "false", "FALSE"])
@pytest.mark.parametrize("dtype", [object, "string", "category"])
def test_constructor_normalizes_and_warns(false, dtype):
    source = _text_frame(false).astype(dtype)
    before = source.copy()

    with pytest.warns(UserWarning, match=r"converted 5 text cell.*read_tsv") as caught:
        table = SmallVariationTable(source)

    assert caught[0].filename == __file__
    assert table.loc["CDKN2A", "S2"] is False
    assert table.loc["CDKN2A", "S1"] == "Missense_Mutation"
    assert table.to_binary_table().sum(axis=1).tolist() == [1, 2]
    assert table.add_freq().feature_metadata["freq"].tolist() == [0.25, 0.5]
    pd.testing.assert_frame_equal(source, before)


@pytest.mark.parametrize("true", ["True", "true", "TRUE"])
def test_string_true_counts_as_mutated(true):
    with pytest.warns(UserWarning, match="converted 2 text"):
        table = SmallVariationTable({"S1": [true], "S2": ["False"]}, index=["TP53"])
    assert table.loc["TP53", "S1"] is True
    assert table.to_binary_table().loc["TP53"].tolist() == [True, False]


def test_real_booleans_missing_and_class_names_do_not_warn():
    frame = _text_frame(False)
    frame.loc["TP53", "S1"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table = SmallVariationTable(frame)
        assert table.add_freq().feature_metadata["freq"].tolist() == [0.25, 0.5]
    assert pd.isna(table.loc["TP53", "S1"])


def test_constructor_keeps_metadata_mask_and_attrs():
    source = PivotTable(_text_frame())
    source.sample_metadata["subtype"] = ["A", "A", "B", "B"]
    source.feature_metadata["chrom"] = ["9", "17"]
    source.observation_mask = ObservationMask(
        pd.DataFrame(True, index=source.index, columns=source.columns)
    )
    source.attrs["pymaftools_inputs"] = [{"path": "x"}]

    with pytest.warns(UserWarning, match="converted"):
        table = SmallVariationTable(source)

    assert table.sample_metadata["subtype"].tolist() == ["A", "A", "B", "B"]
    assert table.feature_metadata["chrom"].tolist() == ["9", "17"]
    assert table.observation_mask is not None
    assert table.attrs["pymaftools_inputs"] == [{"path": "x"}]
    freq = table.add_freq(group_col="subtype").feature_metadata
    assert freq["A_freq"].tolist() == [0.5, 0.0]
    assert freq["B_freq"].tolist() == [0.0, 1.0]


def test_text_written_after_construction_is_guarded():
    table = SmallVariationTable(_text_frame(False))
    table.feature_metadata["Hugo_Symbol"] = table.index
    table.loc["CDKN2A", "S2"] = "False"

    with pytest.warns(UserWarning, match="converted 1 text"):
        assert table.to_binary_table().loc["CDKN2A"].sum() == 1
    with pytest.warns(UserWarning, match="converted 1 text"):
        assert table.add_freq().feature_metadata.loc["CDKN2A", "freq"] == 0.25
    with pytest.warns(UserWarning, match="converted 1 text"):
        gene_table = table.to_gene_level()
    assert gene_table.to_binary_table().loc["CDKN2A"].sum() == 1


def test_astype_str_still_returns_text():
    table = SmallVariationTable(_text_frame(False))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert table.astype(str).loc["CDKN2A", "S2"] == "False"


@pytest.mark.parametrize("table_cls", [SmallVariationTable, PivotTable])
def test_read_tsv_reads_false_as_wild_type(table_cls, mutation_tsv):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table = table_cls.read_tsv(mutation_tsv)
    assert type(table) is table_cls
    assert table.columns.tolist() == SAMPLES
    assert table.add_freq().feature_metadata["freq"].tolist() == [0.25, 0.5]
    assert table.attrs["pymaftools_inputs"][0]["path"] == str(mutation_tsv)


@pytest.mark.parametrize("table_cls", [CopyNumberVariationTable, ExpressionTable])
def test_read_tsv_numeric_subclasses(table_cls, tmp_path):
    path = tmp_path / "values.csv"
    frame = pd.DataFrame([[0.5, 1.5]], index=["TP53"], columns=["S1", "S2"])
    frame.to_csv(path)
    table = table_cls.read_tsv(path, sep=",")
    assert type(table) is table_cls
    pd.testing.assert_frame_equal(pd.DataFrame(table), frame)


def test_read_tsv_wrong_separator_raises(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text(",S1,S2\nTP53,1,2\n")
    with pytest.raises(ValueError, match="sep=','"):
        PivotTable.read_tsv(path)


@pytest.mark.parametrize("table_cls", [SmallVariationTable, PivotTable])
def test_cohort_gene_never_returns_text_false(table_cls):
    table = table_cls(_text_frame(False))
    table.loc["CDKN2A", "S2"] = "False"
    cohort = Cohort("c")
    cohort.add_table(table, "SNV")
    with pytest.warns(UserWarning, match=r"Cohort.gene\('CDKN2A'\)") as caught:
        gene = cohort.gene("CDKN2A")
    assert caught[0].filename == __file__
    assert gene["SNV"].tolist() == ["Missense_Mutation", False, False, False]
    assert gene.attrs["feature_ids"] == {"SNV": "CDKN2A"}
