from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
import pandas as pd
import copy
import warnings

from .PivotTable import PivotTable
from ._atomic import atomic_output_path
from .._deprecation import deprecated_alias, warn_deprecated
from .pivot_io import (
    check_encoding_schema,
    normalize_string_booleans,
    warn_string_booleans,
)
import sqlite3
from pathlib import Path
from typing import Literal


def _encoding_fields(table: PivotTable) -> dict[str, str]:
    """Bit-layout fields for the HDF5 table registry ("" for plain tables)."""
    fields = {"encoding_version": "", "class_slots_json": ""}
    if hasattr(table, "_encoding_schema"):
        fields.update(table._encoding_schema())
    return fields


def _sample_id_difference(
    expected: pd.Index, actual: pd.Index
) -> tuple[list[object], list[object]]:
    """Return (missing from ``actual``, extra in ``actual``), in input order."""
    return (
        expected[~expected.isin(actual)].tolist(),
        actual[~actual.isin(expected)].tolist(),
    )


def _format_ids(ids: list[object], limit: int = 10) -> str:
    """List sample IDs for a message, giving the total when it is shortened."""
    if len(ids) <= limit:
        return str(ids)
    return f"{str(ids[:limit])[:-1]}, ...] ({len(ids)} in total)"


class Cohort:
    def __init__(self, name: str, description: str = "") -> None:
        """
        Parameters
        ----------
        name : str
            Name of the cohort.
        description : str, optional
            Description of the cohort, by default "".

        Attributes
        ----------
        name : str
            Name of the cohort.
        description : str
            Description of the cohort.
        tables : dict[str, PivotTable]
            A dictionary mapping table names to PivotTable objects.
        sample_metadata : pandas.DataFrame or None
            Combined sample metadata for the entire cohort.
        sample_IDs : pandas.Index or None
            The primary sample index for the cohort.
        """
        self.name = name
        self.description = description
        self.tables: dict[str, PivotTable] = {}
        self.sample_metadata: pd.DataFrame | None = None
        self.sample_IDs: pd.Index | None = None

    def add_sample_metadata(self, new_metadata: pd.DataFrame, source: str = "") -> None:
        """
        Add or merge sample metadata into the cohort.

        Rows are matched by sample ID, so their order does not matter. The
        cohort keeps its own sample order, and new columns are appended in the
        order they have in ``new_metadata``.

        Parameters
        ----------
        new_metadata : pd.DataFrame
            DataFrame containing sample metadata, indexed by sample ID.
        source : str, optional
            Name of the source providing the metadata, used in error messages,
            by default "".

        Raises
        ------
        TypeError
            If ``new_metadata`` is not a pandas DataFrame.
        ValueError
            If ``new_metadata`` has duplicate sample IDs, if its sample IDs
            differ from the cohort's, or if shared columns have conflicting
            values.
        """
        if not isinstance(new_metadata, pd.DataFrame):
            raise TypeError("Sample metadata must be a pandas DataFrame.")

        label = f"Sample metadata from '{source}'" if source else "Sample metadata"
        if not new_metadata.index.is_unique:
            duplicated = new_metadata.index[new_metadata.index.duplicated()].unique()
            raise ValueError(
                f"{label} has duplicate sample IDs: "
                f"{_format_ids(duplicated.tolist())}. Keep one row per sample, "
                "e.g. metadata[~metadata.index.duplicated()]."
            )

        if self.sample_metadata is None:
            self.sample_metadata = new_metadata.copy()
            self.sample_IDs = new_metadata.index
            return

        cohort_samples = self.sample_metadata.index
        missing, extra = _sample_id_difference(cohort_samples, new_metadata.index)
        if missing or extra:
            raise ValueError(
                f"{label} does not match the cohort's sample IDs "
                f"(missing={_format_ids(missing)}, extra={_format_ids(extra)}). "
                "The index must hold sample IDs; if they are in a column, use "
                "metadata.set_index('<sample ID column>'). To drop extra rows "
                "and leave missing samples as NaN: cohort.add_sample_metadata("
                "metadata.reindex(cohort.sample_IDs))."
            )
        new_metadata = new_metadata.loc[cohort_samples]

        existing = self.sample_metadata.columns
        shared_cols = [col for col in new_metadata.columns if col in existing]
        new_cols = [col for col in new_metadata.columns if col not in existing]

        if shared_cols:
            cohort_shared = self.sample_metadata[shared_cols]
            incoming_shared = new_metadata[shared_cols]

            equal_mask = (cohort_shared == incoming_shared) | (
                cohort_shared.isna() & incoming_shared.isna()
            )
            non_equal = equal_mask.columns[~equal_mask.all()]
            if not non_equal.empty:
                raise ValueError(
                    f"Shared metadata columns have conflicting values from '{source}': {', '.join(non_equal)}"
                )

        self.sample_metadata = pd.concat(
            [self.sample_metadata, new_metadata[new_cols]], axis=1
        )

        for key, table in self.tables.items():
            table.sample_metadata = self.sample_metadata.copy()

    def add_table(
        self,
        table: PivotTable,
        table_name: str,
        join: Literal["strict", "inner"] = "strict",
    ) -> None:
        """
        Add a PivotTable to the cohort, aligned to the cohort's sample order.

        Parameters
        ----------
        table : PivotTable
            The PivotTable to add.
        table_name : str
            Name to assign to the table within the cohort.
        join : {"strict", "inner"}, default "strict"
            What to do when the sample IDs differ. ``"strict"`` raises.
            ``"inner"`` keeps only the shared samples: extra samples in
            ``table`` are left out, and cohort samples absent from ``table``
            are removed from the whole cohort, with a warning.

        Raises
        ------
        TypeError
            If ``table`` is not an instance of PivotTable.
        ValueError
            If the sample IDs differ with ``join="strict"``, if no sample is
            shared with ``join="inner"``, or if ``join``, ``table_name`` or the
            table's sample IDs are invalid.
        """
        if not isinstance(table, PivotTable):
            if isinstance(table, str) and isinstance(table_name, PivotTable):
                raise TypeError(
                    "add_table arguments appear swapped. The signature is "
                    "add_table(table, table_name), e.g. "
                    "add_table(mutation_pt, 'mutations')."
                )
            raise TypeError(
                "add_table(table, table_name): 'table' must be a PivotTable, "
                f"got {type(table).__name__}."
            )

        if join not in {"strict", "inner"}:
            raise ValueError(f"join must be 'strict' or 'inner', got {join!r}.")
        if not isinstance(table_name, str) or not table_name:
            raise ValueError("table_name must be a non-empty string.")
        if table_name in self.tables:
            raise ValueError(f"Cohort already contains a table named '{table_name}'.")
        if not table.columns.is_unique:
            raise ValueError(
                f"Table '{table_name}' contains duplicate sample identifiers."
            )
        table._validate_metadata()

        if self.sample_IDs is None:
            self.sample_IDs = table.columns.copy()
            table_to_add = table.copy()
        else:
            expected = pd.Index(self.sample_IDs)
            actual = pd.Index(table.columns)
            missing, extra = _sample_id_difference(expected, actual)
            if (missing or extra) and join == "strict":
                raise ValueError(
                    f"Table '{table_name}' sample identifiers do not exactly "
                    f"match the cohort (missing={_format_ids(missing)}, "
                    f"extra={_format_ids(extra)}). To keep only shared samples, "
                    f"use cohort.add_table(table, '{table_name}', join='inner'), "
                    "or select samples first with table.subset(samples=[...]) "
                    "or cohort.subset(samples=[...])."
                )
            if missing:
                expected = expected[expected.isin(actual)]
                if expected.empty:
                    raise ValueError(
                        f"Table '{table_name}' shares no sample IDs with the "
                        f"cohort (cohort: {_format_ids(missing)}, table: "
                        f"{_format_ids(extra)}). Check that both use the same "
                        "sample ID format."
                    )
                warnings.warn(
                    f"add_table(join='inner') removed {len(missing)} sample(s) "
                    f"from the whole cohort because table '{table_name}' lacks "
                    f"them: {_format_ids(missing)}.",
                    UserWarning,
                    stacklevel=2,
                )
                shared_cohort = self.subset(samples=expected.tolist())
                self.tables = shared_cohort.tables
                self.sample_metadata = shared_cohort.sample_metadata
                self.sample_IDs = shared_cohort.sample_IDs
            table_to_add = table.reindex(columns=expected)

        # Reindex sample_metadata to the cohort's canonical sample order.
        meta = table_to_add.sample_metadata.reindex(self.sample_IDs)

        # Rename columns that would conflict with existing metadata by prefixing table_name
        if self.sample_metadata is not None:
            shared = set(meta.columns) & set(self.sample_metadata.columns)
            conflict = {
                col
                for col in shared
                if not meta[col]
                .reindex(self.sample_metadata.index)
                .equals(self.sample_metadata[col])
            }
            if conflict:
                renamed = ", ".join(
                    f"{col} -> {table_name}_{col}" for col in sorted(conflict)
                )
                warnings.warn(
                    f"Conflicting sample metadata columns detected while adding "
                    f"'{table_name}': {renamed}. Renaming incoming columns with "
                    f"'{table_name}_' prefix to preserve both versions.",
                    UserWarning,
                    stacklevel=2,
                )
                meta = meta.rename(
                    columns={col: f"{table_name}_{col}" for col in conflict}
                )

        self.add_sample_metadata(meta, source=table_name)
        self.tables[table_name] = table_to_add
        table_to_add.sample_metadata = self.sample_metadata.copy()

    def _is_index_matched(self, table: PivotTable) -> bool:
        """
        Check whether a table's sample index matches the cohort's sample IDs.

        Parameters
        ----------
        table : PivotTable
            The table to check.

        Returns
        -------
        bool
            True if the table's sample metadata index matches the cohort's
            sample IDs.
        """
        return table.sample_metadata.index.equals(self.sample_IDs)

    def remove_table(self, table_name: str) -> None:
        """
        Remove a table from the cohort by name.

        Parameters
        ----------
        table_name : str
            Name of the table to remove.
        """
        if table_name in self.tables:
            del self.tables[table_name]

    def subset(self, samples: Iterable[object] | pd.Series | None = None) -> Cohort:
        """
        Create a new Cohort containing only the specified samples.

        Parameters
        ----------
        samples : list of str or boolean mask, optional
            Samples to keep. ``None`` (default) keeps all samples, as in
            :meth:`PivotTable.subset`.

        Returns
        -------
        Cohort
            A new Cohort containing only the specified samples.
        """
        cohort = self.copy()
        if samples is None:
            return cohort
        for table_name, table in cohort.tables.items():
            cohort.tables[table_name] = table.subset(samples=samples)

        if cohort.sample_metadata is not None:
            cohort.sample_metadata = cohort.sample_metadata.loc[samples, :].copy()
            cohort.sample_IDs = cohort.sample_metadata.index.copy()
        elif cohort.tables:
            cohort.sample_IDs = next(iter(cohort.tables.values())).columns.copy()
        else:
            cohort.sample_IDs = pd.Index(samples)
        return cohort

    def copy(self, deep: bool = True) -> Cohort:
        """
        Create a copy of the Cohort.

        Parameters
        ----------
        deep : bool, optional
            If True, perform a deep copy of all tables and metadata.
            If False, perform a shallow copy, by default True.

        Returns
        -------
        Cohort
            A new Cohort instance.
        """
        new_instance = Cohort(self.name, self.description)
        new_instance.tables = copy.deepcopy(self.tables) if deep else self.tables.copy()
        new_instance.sample_metadata = (
            self.sample_metadata.copy(deep=True)
            if deep and self.sample_metadata is not None
            else self.sample_metadata
        )
        new_instance.sample_IDs = (
            self.sample_IDs.copy() if self.sample_IDs is not None else None
        )
        return new_instance

    def __getattr__(self, name: str) -> PivotTable:
        # Read ``tables`` straight from ``__dict__``: during pickle.load /
        # copy.deepcopy the instance exists before ``__dict__`` is restored,
        # and ``self.tables`` would re-enter __getattr__ forever.
        tables = object.__getattribute__(self, "__dict__").get("tables")
        if tables is not None and name in tables:
            return tables[name]
        raise AttributeError(f"'Cohort' object has no attribute '{name}'")

    def gene(
        self,
        symbol: str,
        tables: Iterable[str] | str | None = None,
        *,
        gene_column: str = "gene_name",
        missing: str = "omit",
    ) -> pd.DataFrame:
        """
        Pull one gene across tables as a sample-aligned DataFrame.

        Each table is resolved independently: first an exact match of
        ``symbol`` in ``table.index`` (e.g. a mutation table keyed by HGNC
        symbol), otherwise ``table.feature_metadata[gene_column] == symbol``
        (e.g. expression / CNV tables keyed by Ensembl ID).

        Parameters
        ----------
        symbol : str
            Gene symbol to look up.
        tables : iterable of str, optional
            Table names to search, in output column order. Default: all tables.
        gene_column : str, default "gene_name"
            ``feature_metadata`` column holding gene symbols.
        missing : {"omit", "raise"}, default "omit"
            What to do with a table that does not contain ``symbol``:
            ``"omit"`` skips it, ``"raise"`` raises ``KeyError``.

        Returns
        -------
        pd.DataFrame
            Index = ``self.sample_IDs``; one column per table that contains
            ``symbol``. ``df.attrs["feature_ids"]`` maps each column to the
            feature ID it was read from. Text cells ``"False"``/``"True"`` are
            returned as booleans, with a warning.

        Raises
        ------
        KeyError
            Unknown table name, ``symbol`` absent from every searched table,
            or absent from one table with ``missing="raise"``.
        ValueError
            ``symbol`` maps to more than one feature in a table, or
            ``missing`` is not ``"omit"``/``"raise"``.
        """
        if missing not in {"omit", "raise"}:
            raise ValueError(f"missing must be 'omit' or 'raise', got {missing!r}.")
        available = list(self.tables)
        if tables is None:
            table_names = available
        else:
            table_names = [tables] if isinstance(tables, str) else list(tables)
            unknown = [name for name in table_names if name not in self.tables]
            if unknown:
                raise KeyError(
                    f"Unknown table(s) {unknown} in Cohort('{self.name}'). "
                    f"Available tables: {available}."
                )

        columns: dict[str, pd.Series] = {}
        feature_ids: dict[str, object] = {}
        for table_name in table_names:
            table = self.tables[table_name]
            candidates = table.index[table.index == symbol]
            if len(candidates) == 0 and gene_column in table.feature_metadata:
                symbols = table.feature_metadata[gene_column]
                candidates = symbols.index[symbols == symbol]
            if len(candidates) > 1:
                raise ValueError(
                    f"Gene symbol '{symbol}' maps to {len(candidates)} features "
                    f"in table '{table_name}': {list(candidates)}. Select one "
                    f"explicitly, e.g. cohort.{table_name}.loc['{candidates[0]}']."
                )
            if len(candidates) == 0:
                if missing == "raise":
                    raise KeyError(
                        f"Gene symbol '{symbol}' not found in table "
                        f"'{table_name}' (searched index and "
                        f"feature_metadata['{gene_column}']). Pass "
                        "missing='omit' to skip tables without it."
                    )
                continue
            feature_id = candidates[0]
            row = table.loc[feature_id]
            columns[table_name] = pd.Series(
                row.to_numpy(), index=table.columns, name=table_name
            ).reindex(self.sample_IDs)
            feature_ids[table_name] = feature_id

        if not columns:
            raise KeyError(
                f"Gene symbol '{symbol}' not found in any of tables "
                f"{table_names} (searched index and "
                f"feature_metadata['{gene_column}']). Check the symbol, or pass "
                "gene_column=... if symbols live in another metadata column."
            )
        result, converted_count = normalize_string_booleans(
            pd.DataFrame(columns, index=self.sample_IDs)
        )
        if converted_count:
            warn_string_booleans(converted_count, f"Cohort.gene('{symbol}')")
        result.attrs["feature_ids"] = feature_ids
        return result

    def info(self) -> str:
        """
        Return a summary string of the Cohort structure.

        Returns
        -------
        str
            A tree-formatted summary showing each table's dimensions and
            metadata counts.
        """
        lines = [f"Cohort('{self.name}')"]

        table_names = list(self.tables.keys())
        for i, table_name in enumerate(table_names):
            table = self.tables[table_name]
            n_samples = len(table.columns)
            n_features = len(table.index)
            n_sample_meta = (
                len(table.sample_metadata.columns)
                if hasattr(table, "sample_metadata")
                and table.sample_metadata is not None
                else 0
            )
            n_feature_meta = (
                len(table.feature_metadata.columns)
                if hasattr(table, "feature_metadata")
                and table.feature_metadata is not None
                else 0
            )

            prefix = "└──" if i == len(table_names) - 1 else "├──"
            lines.append(
                f"{prefix} {table_name}: {n_samples} samples × {n_features} features (sample_meta: {n_sample_meta}, feature_meta: {n_feature_meta})"
            )

        if not table_names:
            lines.append("└── (no tables)")

        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return a string representation of the Cohort."""
        return self.info()

    def to_sql_registry(self) -> pd.DataFrame:
        """
        Generate a registry DataFrame for SQL table mapping.

        Creates a mapping between logical table names and their corresponding
        SQL table names for data, sample metadata, and feature metadata.

        Returns
        -------
        pd.DataFrame
            Registry with columns: sql_table_name, cohort_name, table_name,
            type, class_name
        """
        records = [
            {
                "sql_table_name": f"{table_name}{suffix}",
                "cohort_name": self.name,
                "table_name": table_name,
                "type": type_name,
                "class_name": type(self.tables[table_name]).__name__,
            }
            for table_name in self.tables.keys()
            for suffix, type_name in [
                ("", "data"),
                ("__sample_metadata", "sample_metadata"),
                ("__feature_metadata", "feature_metadata"),
            ]
        ]
        return pd.DataFrame(records)

    def to_sqlite(self, db_path: str) -> None:
        """
        Save Cohort to SQLite database format.

        .. deprecated:: 0.4.0
            ``to_sqlite`` will be removed in pymaftools 1.0.
            Use :meth:`to_h5` instead, which supports larger datasets
            without column limits.

        Parameters
        ----------
        db_path : str
            Path to the output SQLite database file.
        """
        from .pivot_io import encode_sqlite_data, warn_sqlite_unpersisted_attributes

        warn_deprecated(
            "Cohort.to_sqlite()",
            "Cohort.to_h5()",
            "HDF5 supports larger datasets.",
        )
        db_path = Path(db_path)

        for table_name, table in self.tables.items():
            if hasattr(table, "_encoding_schema"):
                raise NotImplementedError(
                    f"Table '{table_name}' is a {type(table).__name__} of "
                    "bit-packed codes, which SQLite cannot store safely (signed "
                    "64-bit INTEGER, no class_slots). Use cohort.to_h5(path)."
                )
            warn_sqlite_unpersisted_attributes(table, table_name=table_name)

        registry = self.to_sql_registry()
        with atomic_output_path(db_path) as temporary_path:
            with closing(sqlite3.connect(str(temporary_path))) as conn:
                with conn:
                    for _, row in registry.iterrows():
                        table_name = row["table_name"]
                        sql_table_name = row["sql_table_name"]
                        kind = row["type"]
                        table = (
                            self.tables[table_name].copy().rename_index_and_columns()
                        )

                        if kind == "data":
                            encode_sqlite_data(table).to_sql(
                                sql_table_name, conn, if_exists="replace", index=True
                            )
                        elif kind == "sample_metadata":
                            table.sample_metadata.to_sql(
                                sql_table_name, conn, if_exists="replace", index=True
                            )
                        elif kind == "feature_metadata":
                            table.feature_metadata.to_sql(
                                sql_table_name, conn, if_exists="replace", index=True
                            )

                    registry.to_sql("registry", conn, if_exists="replace", index=False)
        print(f"[Cohort] saved to {db_path}")

    @classmethod
    def read_sqlite(cls, db_path: str) -> Cohort:
        """
        Load Cohort from SQLite database format.

        .. deprecated:: 0.4.0
            ``read_sqlite`` will be removed in pymaftools 1.0.
            Use :meth:`read_h5` instead.

        Parameters
        ----------
        db_path : str
            Path to the SQLite database file.

        Returns
        -------
        Cohort
            Loaded Cohort object.
        """
        from .pivot_io import decode_sqlite_data, quote_sql_identifier

        warn_deprecated("Cohort.read_sqlite()", "Cohort.read_h5()")
        with closing(sqlite3.connect(db_path)) as conn:
            registry_df = pd.read_sql("SELECT * FROM registry", conn)

            cohort_name = registry_df["cohort_name"].iloc[0]
            cohort = cls(cohort_name)

            for table_name in registry_df["table_name"].unique():
                table_rows = registry_df[registry_df["table_name"] == table_name]
                sql_names = dict(zip(table_rows["type"], table_rows["sql_table_name"]))
                data_sql = quote_sql_identifier(sql_names.get("data", table_name))
                sample_meta_sql = quote_sql_identifier(
                    sql_names.get("sample_metadata", f"{table_name}__sample_metadata")
                )
                feature_meta_sql = quote_sql_identifier(
                    sql_names.get("feature_metadata", f"{table_name}__feature_metadata")
                )

                data = pd.read_sql(
                    f"SELECT * FROM {data_sql}", conn, index_col="feature"
                )
                data.columns.name = "sample"
                data = decode_sqlite_data(data)

                sample_metadata = pd.read_sql(
                    f"SELECT * FROM {sample_meta_sql}",
                    conn,
                    index_col="sample",
                )
                feature_metadata = pd.read_sql(
                    f"SELECT * FROM {feature_meta_sql}",
                    conn,
                    index_col="feature",
                )

                table_cls = PivotTable
                if "class_name" in table_rows.columns:
                    raw_class_name = table_rows["class_name"].iloc[0]
                    if pd.notna(raw_class_name):
                        table_cls = PivotTable._subclass_registry.get(
                            str(raw_class_name), PivotTable
                        )

                pivot = table_cls(data)
                pivot.sample_metadata = sample_metadata
                pivot.feature_metadata = feature_metadata
                pivot._validate_metadata()

                cohort.add_table(pivot, table_name)
        print(f"[Cohort] loaded from {db_path}")
        return cohort

    def to_h5(self, h5_path: str, *, verbose: bool = False) -> None:
        """
        Save Cohort to HDF5 format.

        HDF5 format is recommended for large datasets as it doesn't have
        the column limit that SQLite has (~2000 columns).

        Parameters
        ----------
        h5_path : str
            Path to the output HDF5 file.
        verbose : bool, default False
            Print the output path when done.
        """
        h5_path = Path(h5_path)

        with atomic_output_path(h5_path) as temporary_path:
            with pd.HDFStore(str(temporary_path), mode="w") as store:
                cohort_meta = pd.DataFrame(
                    {"name": [self.name], "description": [self.description]}
                )
                store.put("cohort_metadata", cohort_meta)
                if self.sample_metadata is not None:
                    store.put("cohort_sample_metadata", self.sample_metadata)

                table_registry = pd.DataFrame(
                    [
                        {
                            "table_name": table_name,
                            "class_name": type(table).__name__,
                            "storage_key": f"tables/table_{index:06d}",
                            "value_scale": getattr(table, "value_scale", None) or "",
                            **_encoding_fields(table),
                        }
                        for index, (table_name, table) in enumerate(self.tables.items())
                    ],
                    columns=[
                        "table_name",
                        "class_name",
                        "storage_key",
                        "value_scale",
                        "encoding_version",
                        "class_slots_json",
                    ],
                )
                store.put("table_registry", table_registry)

                for row, table in zip(
                    table_registry.to_dict("records"), self.tables.values()
                ):
                    storage_key = row["storage_key"]
                    table_copy = table.copy().rename_index_and_columns()
                    store.put(f"{storage_key}/data", pd.DataFrame(table_copy).T)
                    store.put(
                        f"{storage_key}/sample_metadata", table_copy.sample_metadata
                    )
                    store.put(
                        f"{storage_key}/feature_metadata", table_copy.feature_metadata
                    )
                    if table_copy.sample_manifest is not None:
                        store.put(
                            f"{storage_key}/sample_manifest",
                            table_copy.sample_manifest.to_frame(),
                        )
                    if table_copy.observation_mask is not None:
                        store.put(
                            f"{storage_key}/observation_mask",
                            table_copy.observation_mask.to_frame(),
                        )

        if verbose:
            print(f"[Cohort] saved to {h5_path}")

    @classmethod
    def read_h5(
        cls,
        h5_path: str,
        *,
        tables: Iterable[str] | str | None = None,
        verbose: bool = False,
    ) -> Cohort:
        """
        Load Cohort from HDF5 format.

        Parameters
        ----------
        h5_path : str
            Path to the HDF5 file.
        tables : iterable of str, optional
            Load only these tables (in this order); unselected tables are not
            read from disk. Default: all tables.
        verbose : bool, default False
            Print the input path when done.

        Raises
        ------
        KeyError
            If ``tables`` names a table that is not in the file.

        Returns
        -------
        Cohort
            Loaded Cohort object.
        """
        with pd.HDFStore(str(h5_path), mode="r") as store:
            cohort_meta = store.get("cohort_metadata")
            cohort = cls(
                name=cohort_meta["name"].iloc[0],
                description=cohort_meta["description"].iloc[0],
            )
            # Absent from files written before 0.6.0; tables carry a copy.
            if "cohort_sample_metadata" in store:
                cohort.add_sample_metadata(store.get("cohort_sample_metadata"))

            table_registry = store.get("table_registry")
            has_class_info = "class_name" in table_registry.columns
            if not has_class_info:
                warnings.warn(
                    f"HDF5 file '{h5_path}' was written without class info; "
                    "all tables will be loaded as PivotTable. Re-save with "
                    "to_h5() to preserve subclass type.",
                    UserWarning,
                    stacklevel=2,
                )

            if tables is not None:
                requested = list(
                    dict.fromkeys([tables] if isinstance(tables, str) else tables)
                )
                stored = table_registry["table_name"].tolist()
                unknown = [name for name in requested if name not in stored]
                if unknown:
                    raise KeyError(
                        f"Table(s) {unknown} not found in '{h5_path}'. "
                        f"Tables in file: {stored}."
                    )
                table_registry = (
                    table_registry.set_index("table_name", drop=False)
                    .loc[requested]
                    .reset_index(drop=True)
                )

            for _, row in table_registry.iterrows():
                table_name = row["table_name"]
                storage_key = (
                    row["storage_key"]
                    if "storage_key" in table_registry.columns
                    else table_name
                )
                data = store.get(f"{storage_key}/data").T
                sample_metadata = store.get(f"{storage_key}/sample_metadata")
                feature_metadata = store.get(f"{storage_key}/feature_metadata")
                keys = set(store.keys())
                sample_manifest_key = f"/{storage_key}/sample_manifest"
                observation_mask_key = f"/{storage_key}/observation_mask"

                table_cls = PivotTable
                if has_class_info:
                    class_name = row["class_name"]
                    table_cls = PivotTable._subclass_registry.get(class_name)
                    if table_cls is None:
                        warnings.warn(
                            f"Unknown PivotTable subclass '{class_name}' for table "
                            f"'{table_name}'; falling back to PivotTable. Ensure the "
                            "module defining the subclass is imported.",
                            UserWarning,
                            stacklevel=2,
                        )
                        table_cls = PivotTable

                check_encoding_schema(
                    table_cls,
                    {key: row[key] for key in table_registry.columns},
                    source=f"Cohort table '{table_name}' in '{h5_path}'",
                )
                pivot = table_cls(data)
                if "value_scale" in table_registry.columns and hasattr(
                    pivot, "value_scale"
                ):
                    raw_scale = row["value_scale"]
                    if pd.notna(raw_scale) and str(raw_scale):
                        pivot.value_scale = str(raw_scale)
                pivot.sample_metadata = sample_metadata
                pivot.feature_metadata = feature_metadata
                if sample_manifest_key in keys:
                    from .SampleManifest import SampleManifest

                    pivot.sample_manifest = SampleManifest(
                        store.get(sample_manifest_key)
                    )
                if observation_mask_key in keys:
                    from .ObservationMask import ObservationMask

                    pivot.observation_mask = ObservationMask(
                        store.get(observation_mask_key).reindex(
                            index=pivot.index,
                            columns=pivot.columns,
                        )
                    )
                pivot._validate_metadata()

                cohort.add_table(pivot, table_name)

        if verbose:
            print(f"[Cohort] loaded from {h5_path}")
        return cohort

    to_hdf5 = deprecated_alias(to_h5, "Cohort.to_hdf5()", "Cohort.to_h5()")
    read_hdf5 = classmethod(
        deprecated_alias(read_h5.__func__, "Cohort.read_hdf5()", "Cohort.read_h5()")
    )


# cohort = Cohort(name="ASC")
# cohort.add_table(cnv_table, "CNV")
# cohort.add_table(snv_table, "SNV")
# cohort.subset(samples=["AS_001_T", "AS_001_A", "AS_001_S"]).SNV
