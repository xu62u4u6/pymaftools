"""Tests for Cohort pickling, gene-level access and selective HDF5 loading."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from pymaftools import CopyNumberVariationTable, ExpressionTable
from pymaftools.core.Cohort import Cohort
from pymaftools.core.PivotTable import PivotTable

SAMPLES = ["S1", "S2", "S3"]


def _mutations() -> PivotTable:
    """Mutation table keyed by HGNC symbol."""
    return PivotTable(
        pd.DataFrame(
            {
                "S1": ["Missense_Mutation", False],
                "S2": [False, "Nonsense_Mutation"],
                "S3": [False, False],
            },
            index=["CDKN2A", "TP53"],
        )
    )


def _expression() -> ExpressionTable:
    """Expression keyed by Ensembl ID; DUP1 maps to two IDs."""
    table = ExpressionTable(
        pd.DataFrame(
            np.arange(12, dtype=float).reshape(4, 3),
            index=["ENSG01", "ENSG02", "ENSG03a", "ENSG03b"],
            columns=SAMPLES,
        )
    )
    table.feature_metadata["gene_name"] = ["CDKN2A", "SOX2", "DUP1", "DUP1"]
    return table


def _cnv() -> CopyNumberVariationTable:
    table = CopyNumberVariationTable(
        pd.DataFrame(
            [[0.0, 2.0, 1.0], [5.0, 3.0, 2.0]],
            index=["ENSG01", "ENSG02"],
            columns=SAMPLES,
        )
    )
    table.feature_metadata["gene_name"] = ["CDKN2A", "SOX2"]
    return table


def _methylation() -> PivotTable:
    """Probe-level table with no gene annotation."""
    return PivotTable(
        pd.DataFrame([[0.1, 0.8, np.nan]], index=["cg13601799"], columns=SAMPLES)
    )


@pytest.fixture
def multiomics_cohort() -> Cohort:
    cohort = Cohort("multiomics")
    cohort.add_table(_mutations(), "mutations")
    cohort.add_table(_expression(), "expression")
    cohort.add_table(_cnv(), "cnv_gene")
    cohort.add_table(_methylation(), "methylation")
    return cohort


class TestCohortPickle:
    def test_pickle_round_trip(self, multiomics_cohort):
        restored = pickle.loads(pickle.dumps(multiomics_cohort))

        assert list(restored.tables) == list(multiomics_cohort.tables)
        assert restored.sample_IDs.equals(multiomics_cohort.sample_IDs)
        pd.testing.assert_frame_equal(
            pd.DataFrame(restored.cnv_gene), pd.DataFrame(multiomics_cohort.cnv_gene)
        )

    def test_deepcopy(self, multiomics_cohort):
        clone = copy.deepcopy(multiomics_cohort)
        clone.tables["cnv_gene"].iloc[0, 0] = 99.0

        assert multiomics_cohort.tables["cnv_gene"].iloc[0, 0] == 0.0

    def test_missing_attribute_still_raises_attribute_error(self, multiomics_cohort):
        with pytest.raises(AttributeError, match="no attribute 'nope'"):
            multiomics_cohort.nope


class TestCohortGene:
    def test_index_and_feature_metadata_hits_are_aligned(self, multiomics_cohort):
        result = multiomics_cohort.gene("CDKN2A")

        assert list(result.columns) == ["mutations", "expression", "cnv_gene"]
        assert result.index.equals(multiomics_cohort.sample_IDs)
        assert result["mutations"].tolist() == ["Missense_Mutation", False, False]
        assert result["expression"].tolist() == [0.0, 1.0, 2.0]
        assert result["cnv_gene"].tolist() == [0.0, 2.0, 1.0]
        assert result.attrs["feature_ids"] == {
            "mutations": "CDKN2A",
            "expression": "ENSG01",
            "cnv_gene": "ENSG01",
        }

    def test_feature_metadata_only_hit(self, multiomics_cohort):
        result = multiomics_cohort.gene("SOX2")

        assert list(result.columns) == ["expression", "cnv_gene"]
        assert result["cnv_gene"].tolist() == [5.0, 3.0, 2.0]

    def test_index_hit_on_probe_table(self, multiomics_cohort):
        result = multiomics_cohort.gene("cg13601799", tables=["methylation"])

        assert list(result.columns) == ["methylation"]
        assert result["methylation"].iloc[1] == 0.8

    def test_tables_order_and_single_name(self, multiomics_cohort):
        result = multiomics_cohort.gene("CDKN2A", tables=["cnv_gene", "mutations"])
        assert list(result.columns) == ["cnv_gene", "mutations"]

        single = multiomics_cohort.gene("CDKN2A", tables="cnv_gene")
        assert list(single.columns) == ["cnv_gene"]

    def test_index_follows_cohort_sample_order(self, multiomics_cohort):
        subset = multiomics_cohort.subset(["S3", "S1"])
        result = subset.gene("CDKN2A", tables=["cnv_gene"])

        assert result.index.tolist() == ["S3", "S1"]
        assert result["cnv_gene"].tolist() == [1.0, 0.0]

    def test_one_to_many_symbol_raises_with_candidates(self, multiomics_cohort):
        with pytest.raises(ValueError) as excinfo:
            multiomics_cohort.gene("DUP1", tables=["expression"])

        message = str(excinfo.value)
        assert "expression" in message
        assert "DUP1" in message
        assert "ENSG03a" in message and "ENSG03b" in message

    def test_unknown_table_raises_listing_available(self, multiomics_cohort):
        with pytest.raises(KeyError) as excinfo:
            multiomics_cohort.gene("CDKN2A", tables=["expresion"])

        message = str(excinfo.value)
        assert "expresion" in message
        for name in ("mutations", "expression", "cnv_gene", "methylation"):
            assert name in message

    def test_symbol_absent_everywhere_raises(self, multiomics_cohort):
        with pytest.raises(KeyError, match="not found in any"):
            multiomics_cohort.gene("NOT_A_GENE")

    def test_missing_omit_skips_tables_without_symbol(self, multiomics_cohort):
        result = multiomics_cohort.gene(
            "CDKN2A", tables=["methylation", "cnv_gene"], missing="omit"
        )
        assert list(result.columns) == ["cnv_gene"]

    def test_missing_raise_names_the_table(self, multiomics_cohort):
        with pytest.raises(KeyError, match="methylation"):
            multiomics_cohort.gene(
                "CDKN2A", tables=["cnv_gene", "methylation"], missing="raise"
            )

    def test_invalid_missing_value(self, multiomics_cohort):
        with pytest.raises(ValueError, match="'omit' or 'raise'"):
            multiomics_cohort.gene("CDKN2A", missing="skip")

    def test_custom_gene_column(self, multiomics_cohort):
        cohort = multiomics_cohort.copy()
        cohort.tables["cnv_gene"].feature_metadata["symbol"] = ["P16", "SRY2"]

        result = cohort.gene("P16", tables=["cnv_gene"], gene_column="symbol")
        assert result["cnv_gene"].tolist() == [0.0, 2.0, 1.0]


class TestCohortReadH5Tables:
    def test_selective_load(self, multiomics_cohort, tmp_path):
        h5_path = tmp_path / "cohort.h5"
        multiomics_cohort.to_h5(h5_path)

        loaded = Cohort.read_h5(h5_path, tables=["cnv_gene", "mutations"])

        assert list(loaded.tables) == ["cnv_gene", "mutations"]
        assert isinstance(loaded.cnv_gene, CopyNumberVariationTable)
        assert loaded.sample_IDs.tolist() == SAMPLES
        assert loaded.gene("CDKN2A")["cnv_gene"].tolist() == [0.0, 2.0, 1.0]

    def test_default_loads_all_tables(self, multiomics_cohort, tmp_path):
        h5_path = tmp_path / "cohort.h5"
        multiomics_cohort.to_h5(h5_path)

        loaded = Cohort.read_h5(h5_path)
        assert list(loaded.tables) == list(multiomics_cohort.tables)

    def test_unknown_table_raises_listing_file_tables(
        self, multiomics_cohort, tmp_path
    ):
        h5_path = tmp_path / "cohort.h5"
        multiomics_cohort.to_h5(h5_path)

        with pytest.raises(KeyError) as excinfo:
            Cohort.read_h5(h5_path, tables=["cnv_gene", "rppa"])

        message = str(excinfo.value)
        assert "rppa" in message
        for name in ("mutations", "expression", "cnv_gene", "methylation"):
            assert name in message
