"""Gene x sample table of per-class variant counts, bit-packed into ``uint64``.

Built by :meth:`pymaftools.MAF.to_variant_class_counts`. Each cell records how
many events of every variant class a gene has in a sample (0, 1, 2, or 3
meaning 3 or more); the bit layout lives in :mod:`.class_counts`.

Cells are codes, not quantities: ``2**32 + 1`` is "one Missense plus two
Frame_Shift_Del", not a big number. Operations that would treat codes as
numbers (sums, means, variance filters, PCA, similarity, arithmetic) raise
with the call to use instead. Extract numbers explicitly first with
:meth:`~VariantClassCountTable.hit_count`,
:meth:`~VariantClassCountTable.class_count`,
:meth:`~VariantClassCountTable.has_class` or
:meth:`~VariantClassCountTable.to_binary_table`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import class_counts
from .PivotTable import PivotTable, _carry_inputs_attr

_UINT64 = np.dtype(np.uint64)


def _guard_message(op: str, fix_hint: str) -> str:
    return (
        f"{op} cannot be applied directly to VariantClassCountTable because "
        "cells store bit-packed per-class variant counts, not plain numbers. "
        f"{fix_hint}"
    )


def _holds_codes(frame: pd.DataFrame) -> bool:
    return all(dtype == _UINT64 for dtype in frame.dtypes)


def _validated_codes(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` as uint64 codes, or raise on values that are not codes."""
    if _holds_codes(frame):
        return frame
    if frame.size == 0:
        return frame.astype(np.uint64)
    for column, dtype in frame.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_integer_dtype(
            dtype
        ):
            raise TypeError(
                "VariantClassCountTable cells must be non-negative integer "
                f"codes; column {column!r} has dtype {dtype}. Build the table "
                "with maf.to_variant_class_counts() instead of wrapping other "
                "values."
            )
    if frame.isna().to_numpy().any():
        raise ValueError(
            "VariantClassCountTable cells cannot be missing (NaN/NA); 0 means "
            "no recorded event and unobserved cells belong in ObservationMask."
        )
    if (frame.to_numpy() < 0).any():
        raise ValueError("VariantClassCountTable cells cannot be negative.")
    return frame.astype(np.uint64)


def _validated_fill_value(fill_value: Any, op: str) -> np.uint64:
    """Only 0 ("no recorded event") may fill cells a reindex or merge adds."""
    is_zero = (
        isinstance(fill_value, (int, np.integer))
        and not isinstance(fill_value, (bool, np.bool_))
        and int(fill_value) == 0
    )
    if not is_zero:
        raise ValueError(
            f"{op}(fill_value={fill_value!r}) is not allowed on "
            "VariantClassCountTable: new cells must be 0 (no recorded event, "
            "the default) so codes stay uint64. Leave fill_value at its "
            "default; cells added by the reindex are marked unobserved in the "
            "ObservationMask automatically when one is attached."
        )
    return np.uint64(0)


class VariantClassCountTable(PivotTable):
    """Gene x sample matrix of bit-packed per-class variant counts.

    Same rows, columns, metadata and sample universe as
    :meth:`MAF.to_gene_table`, but a cell keeps how many events of each
    variant class occurred instead of collapsing two or more into
    ``"Multi_Hit"``. A cell is non-zero exactly where ``to_gene_table()`` is
    not ``False``.

    Query it with :meth:`has_class`, :meth:`hit_count`, :meth:`class_count`,
    :meth:`decode_cell` or :meth:`to_binary_table`; each returns an ordinary
    :class:`PivotTable` that carries the metadata, ``ObservationMask`` and
    ``SampleManifest``. ``hit_count(TRUNCATING_CLASSES) >= 2`` marks two
    truncating events: a two-hit *candidate* only, since a MAF has no
    phasing (cis vs. trans) or copy-number/LOH information.

    Examples
    --------
    >>> table = maf.to_variant_class_counts()
    >>> table.has_truncating()                  # bool PivotTable
    >>> table.hit_count(table.TRUNCATING_CLASSES) >= 2
    >>> table.decode_cell("TP53", "sample_1")   # {"Nonsense_Mutation": 1, ...}
    """

    _metadata = [*PivotTable._metadata, "class_slots"]

    ENCODING_VERSION = class_counts.ENCODING_VERSION
    """Bit layout identifier written to and checked against saved files."""

    TRUNCATING_CLASSES = class_counts.TRUNCATING_CLASSES
    """Classes used by :meth:`has_truncating`."""

    def __init__(self, data: Any = None, *args: Any, **kwargs: Any) -> None:
        if args or kwargs or not isinstance(data, pd.DataFrame):
            frame = pd.DataFrame(data, *args, **kwargs)
        else:
            frame = data
        super().__init__(_validated_codes(frame))
        self.class_slots: tuple[str, ...] = tuple(
            getattr(data, "class_slots", None) or class_counts.CLASS_SLOTS
        )

    @property
    def _constructor(self):
        # pandas builds every derived frame through here. Results that are no
        # longer uint64 codes (``table != 0``, ``isna()``, ``astype(int)``)
        # become plain PivotTables, so they can be summed like any table.
        def _new_constructor(*args, **kwargs):
            frame = pd.DataFrame(*args, **kwargs)
            table_cls = type(self) if _holds_codes(frame) else PivotTable
            obj = table_cls(frame)
            obj._copy_metadata(self)
            obj._validate_metadata()
            return obj

        return _new_constructor

    @property
    def encoding_version(self) -> str:
        """Bit layout of the cells (``"bit_sliced_2bit_v1"``)."""
        return self.ENCODING_VERSION

    def info(self) -> str:
        """Summary that states the cells are bit-packed codes."""
        lines = super().info().splitlines()
        nonzero = int(np.count_nonzero(self._codes()))
        lines[0] = (
            f"VariantClassCountTable(samples={len(self.columns)}, "
            f"features={len(self.index)}): bit-packed per-class variant "
            "counts, not raw integers"
        )
        lines.insert(
            1,
            f"├── encoding: {self.encoding_version}, "
            f"{len(self.class_slots)} class slots, {nonzero} non-zero cells",
        )
        lines.append(
            "Query with .decode_cell(), .has_class(), .hit_count(), "
            ".class_count() or .to_binary_table()."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Queries
    # ------------------------------------------------------------------ #

    def _codes(self) -> np.ndarray:
        return self.to_numpy(dtype=np.uint64)

    def _positions(self, classes: str | Iterable[str]) -> list[int]:
        names = [classes] if isinstance(classes, str) else list(classes)
        if not names:
            raise ValueError(
                "classes is empty; pass one or more of "
                f"{list(self.class_slots)}, or use hit_count() for all classes."
            )
        return [class_counts.slot_position(name, self.class_slots) for name in names]

    def _derived(self, values: np.ndarray, table_cls: type = PivotTable):
        """Wrap ``values`` (same shape) with this table's metadata and context."""
        result = table_cls._from_dataframe(
            pd.DataFrame(values, index=self.index, columns=self.columns),
            self.feature_metadata,
            self.sample_metadata,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )
        _carry_inputs_attr(self, result)
        return result

    def class_count(self, variant_class: str) -> PivotTable:
        """Events of one class per cell: 0, 1, 2, or 3 (meaning 3 or more)."""
        position = class_counts.slot_position(variant_class, self.class_slots)
        return self._derived(class_counts.count_array(self._codes(), position))

    def hit_count(self, classes: str | Iterable[str] | None = None) -> PivotTable:
        """Events summed over ``classes`` per cell (each class capped at 3).

        ``classes=None`` sums every class. ``hit_count(TRUNCATING_CLASSES) >=
        2`` finds two truncating events, of the same or different classes.
        """
        positions = (
            range(len(self.class_slots))
            if classes is None
            else self._positions(classes)
        )
        codes = self._codes()
        total = np.zeros(codes.shape, dtype=np.int64)
        for position in positions:
            total += class_counts.count_array(codes, position)
        return self._derived(total)

    def has_class(self, classes: str | Iterable[str]) -> PivotTable:
        """Whether each cell has at least one event of any of ``classes``."""
        present = class_counts.presence_array(self._codes(), self._positions(classes))
        return self._derived(present)

    def has_truncating(self) -> PivotTable:
        """Whether each cell has a truncating event (see ``TRUNCATING_CLASSES``)."""
        return self.has_class(self.TRUNCATING_CLASSES)

    def decode_cell(self, feature: object, sample: object) -> dict[str, int]:
        """Class -> capped count for one cell; ``{}`` when it has no event."""
        return class_counts.decode(self.at[feature, sample], self.class_slots)

    def to_binary_table(
        self,
        threshold: float | None = None,
        comparison: Literal["gt", "ge", "lt", "le", "abs_gt"] = "gt",
    ) -> PivotTable:
        """Bool PivotTable, True where the cell has any event."""
        if threshold is not None:
            raise ValueError(
                _guard_message(
                    "to_binary_table(threshold=...)",
                    "Call table.to_binary_table() without a threshold for "
                    "presence, or threshold explicit counts, e.g. "
                    "table.hit_count(classes) >= 2 or "
                    "table.class_count('Missense_Mutation') >= 2.",
                )
            )
        return self._derived(self._codes() != 0)

    @property
    def plot(self):
        """Plots that decode the codes first (see :class:`VariantClassCountPlot`).

        ``table.plot.oncoplot()`` draws the decoded summary table and
        ``table.plot.somatic_interactions()`` tests presence; other plots raise
        with the conversion to use.
        """
        from ..plot.VariantClassCountPlot import VariantClassCountPlot

        return VariantClassCountPlot(self)

    def to_jsonable_record(self) -> dict[str, Any]:
        """JSON-ready record with decoded cells (used by ``pymaftools.to_json``).

        Raw codes are never emitted: they are meaningless without the bit
        layout and lose precision above 2**53 in JSON readers. Only cells with
        at least one event are listed, as ``{class: count}`` (3 means 3+).
        """
        codes = self._codes()
        rows, cols = np.nonzero(codes)
        return {
            "table_type": type(self).__name__,
            "encoding_version": self.encoding_version,
            "class_slots": list(self.class_slots),
            "count_cap": 3,
            "n_features": int(self.shape[0]),
            "n_samples": int(self.shape[1]),
            "samples": [str(sample) for sample in self.columns],
            "cells": [
                {
                    "feature": str(self.index[row]),
                    "sample": str(self.columns[col]),
                    "counts": class_counts.decode(codes[row, col], self.class_slots),
                }
                for row, col in zip(rows, cols)
            ],
        }

    def to_summary_table(self):
        """Lossy bridge to the legacy string table (``SmallVariationTable``).

        Cells become ``False``, the single class name, or ``"Multi_Hit"``, as
        in :meth:`MAF.to_gene_table`. Classes outside ``class_slots`` appear
        as ``"Unknown"`` rather than their original label.
        """
        from .SmallVariationTable import SmallVariationTable

        codes = self._codes()
        total = np.zeros(codes.shape, dtype=np.int64)
        for position in range(len(self.class_slots)):
            total += class_counts.count_array(codes, position)
        summary = np.full(codes.shape, False, dtype=object)
        single = total == 1
        if single.any():
            # One event means exactly one low-plane bit is set.
            low = codes[single] & np.uint64(0xFFFFFFFF)
            positions = np.log2(low.astype(np.float64)).astype(int)
            summary[single] = np.asarray(self.class_slots, dtype=object)[positions]
        summary[total >= 2] = "Multi_Hit"
        return self._derived(summary, SmallVariationTable)

    # ------------------------------------------------------------------ #
    #  Structural operations that must keep uint64 codes
    # ------------------------------------------------------------------ #

    def reindex(
        self,
        index: Any = None,
        columns: Any = None,
        *args: Any,
        fill_value: Any = 0,
        feature_fill_value: Any = np.nan,
        sample_fill_value: Any = np.nan,
        **kwargs: Any,
    ) -> "VariantClassCountTable":
        """Reindex like :meth:`PivotTable.reindex`; new cells are always 0.

        A NaN or other fill would upcast codes to float64 and corrupt bits
        above 2**53, so any ``fill_value`` other than 0 raises.
        """
        return super().reindex(
            index,
            columns,
            *args,
            fill_value=_validated_fill_value(fill_value, "reindex"),
            feature_fill_value=feature_fill_value,
            sample_fill_value=sample_fill_value,
            **kwargs,
        )

    def _merge_frame(self, features: pd.Index) -> pd.DataFrame:
        frame = pd.DataFrame(self)
        if frame.index.equals(features):
            return frame
        return frame.reindex(index=features, fill_value=np.uint64(0))

    @staticmethod
    def merge(
        tables: list["VariantClassCountTable"],
        fill_value: Any = 0,
        feature_fill_value: Any = np.nan,
        sample_fill_value: Any = np.nan,
        join: Literal["inner", "outer"] = "outer",
    ) -> "VariantClassCountTable":
        """Merge tables along samples, like :meth:`PivotTable.merge`.

        Every input must be a VariantClassCountTable with the same
        ``class_slots``. Cells missing from a table are 0 and codes stay
        uint64; ``ObservationMask`` marks those cells unobserved.
        """
        tables = list(tables)
        wrong = sorted(
            {
                type(table).__name__
                for table in tables
                if not isinstance(table, VariantClassCountTable)
            }
        )
        if wrong:
            raise TypeError(
                f"VariantClassCountTable.merge() got {wrong}; every input must "
                "be a VariantClassCountTable. Merge the legacy tables "
                "separately, or rebuild them with maf.to_variant_class_counts()."
            )
        if len({table.class_slots for table in tables}) > 1:
            raise ValueError(
                "Cannot merge VariantClassCountTables with different "
                "class_slots: their bit positions mean different variant "
                "classes. Rebuild them with the same pymaftools version."
            )
        merged = PivotTable._merge(
            tables,
            fill_value=_validated_fill_value(fill_value, "merge"),
            feature_fill_value=feature_fill_value,
            sample_fill_value=sample_fill_value,
            join=join,
        )
        result = VariantClassCountTable._from_dataframe(
            merged,
            merged.feature_metadata,
            merged.sample_metadata,
            observation_mask=merged.observation_mask,
            sample_manifest=merged.sample_manifest,
        )
        result.class_slots = tables[0].class_slots
        return result

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #

    def _encoding_schema(self) -> dict[str, str]:
        """Fields saved next to the codes so a reader can verify the layout."""
        return {
            "encoding_version": self.encoding_version,
            "class_slots_json": json.dumps(list(self.class_slots)),
        }

    @classmethod
    def _check_encoding_schema(
        cls, encoding_version: Any, class_slots_json: Any, *, source: str
    ) -> None:
        """Raise unless saved codes use this version's bit layout."""
        if encoding_version != cls.ENCODING_VERSION:
            raise ValueError(
                f"{source} stores VariantClassCountTable codes with encoding "
                f"{encoding_version!r}; this pymaftools reads only "
                f"{cls.ENCODING_VERSION!r}. Re-create the table with "
                "maf.to_variant_class_counts()."
            )
        try:
            saved_slots = tuple(json.loads(class_slots_json))
        except (TypeError, ValueError):
            saved_slots = None
        if saved_slots != class_counts.CLASS_SLOTS:
            raise ValueError(
                f"{source} stores class_slots {class_slots_json!r}, which do not "
                "match this pymaftools version's bit order "
                f"{list(class_counts.CLASS_SLOTS)}; decoding would assign "
                "counts to the wrong variant classes. Re-create the table with "
                "maf.to_variant_class_counts()."
            )

    def to_sqlite(self, db_path: str) -> None:
        """Not supported: SQLite cannot hold the codes safely."""
        raise NotImplementedError(
            _guard_message(
                "to_sqlite()",
                "SQLite is deprecated, drops class_slots, and its signed "
                "64-bit INTEGER cannot store bit 63. Use table.to_h5(path) and "
                "PivotTable.read_h5(path) instead.",
            )
        )

    @classmethod
    def read_sqlite(cls, db_path: str) -> "VariantClassCountTable":
        """Not supported: VariantClassCountTable is never written to SQLite."""
        raise NotImplementedError(
            "VariantClassCountTable cannot be read from SQLite (it is never "
            "written there). Use PivotTable.read_h5(path) instead."
        )

    def pca(self, to_binary: bool = False):
        """PCA on presence only: call ``pca(to_binary=True)``."""
        if not to_binary:
            raise TypeError(
                _guard_message(
                    "pca()",
                    "Use table.pca(to_binary=True) for presence, or "
                    "table.hit_count().pca() for event counts.",
                )
            )
        return super().pca(to_binary=True)


def _blocked_method(op: str, fix_hint: str):
    def method(self, *args: Any, **kwargs: Any):
        raise TypeError(_guard_message(op, fix_hint))

    method.__doc__ = f"Not supported on bit-packed codes. {fix_hint}"
    return method


_ARITHMETIC_HINT = (
    "Extract counts first, e.g. table.hit_count(...) or "
    "table.class_count(...), and do the arithmetic on that."
)

# Every operation that would read codes as numbers raises with the call to
# use instead (notes/variant_class_count_table/method_guardrails.json).
_BLOCKED_METHODS: dict[str, str] = {
    "filter_by_variance": (
        "Use table.filter_by_freq() for presence filtering, or "
        "table.hit_count().filter_by_variance(...)."
    ),
    "filter_by_statistical_test": (
        "Use table.mutation_enrichment_test(...) for presence enrichment, or "
        "table.hit_count(classes).filter_by_statistical_test(...)."
    ),
    "compute_similarity": (
        "Convert explicitly first: "
        "table.to_binary_table().compute_similarity(method='jaccard') or "
        "table.hit_count().compute_similarity(...)."
    ),
    "to_hierarchical_clustering": (
        "Convert explicitly first: "
        "table.to_binary_table().to_hierarchical_clustering(...) or "
        "table.hit_count().to_hierarchical_clustering(...)."
    ),
    "to_anndata": (
        "AnnData.X would hold codes that downstream tools read as counts. "
        "Convert explicitly first: table.to_binary_table().to_anndata() or "
        "table.hit_count().to_anndata()."
    ),
    "sum": (
        "Use table.to_binary_table().sum(...) to count mutated samples/genes, "
        "or table.hit_count().sum(...) for total hits."
    ),
    "mean": "Use table.calculate_feature_frequency() or table.hit_count().mean(...).",
    "std": "Use table.hit_count().std(...) or table.to_binary_table().std(...).",
    "var": "Use table.hit_count().var(...) or table.to_binary_table().var(...).",
    "median": "Use table.hit_count().median(...).",
    "min": "Use table.hit_count().min(...) or table.class_count(cls).min(...).",
    "max": "Use table.hit_count().max(...) or table.class_count(cls).max(...).",
    "corr": "Use table.somatic_interactions() or table.hit_count().corr(...).",
    "cov": "Use table.hit_count().cov(...).",
    "cumsum": "Use table.hit_count().cumsum(...).",
    "prod": "Use table.hit_count().prod(...).",
    "cumprod": "Use table.hit_count().cumprod(...).",
    "quantile": "Use table.hit_count().quantile(...).",
    "describe": "Use table.hit_count().describe() or table.info().",
}
for _name in (
    "add", "radd", "sub", "rsub", "mul", "rmul", "div", "rdiv",
    "truediv", "rtruediv", "floordiv", "rfloordiv", "mod", "rmod",
    "pow", "rpow", "dot",
):  # fmt: skip
    _BLOCKED_METHODS[_name] = _ARITHMETIC_HINT
for _name in (
    "add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv",
    "floordiv", "rfloordiv", "mod", "rmod", "pow", "rpow", "matmul",
    "rmatmul", "divmod", "rdivmod",
):  # fmt: skip
    _BLOCKED_METHODS[f"__{_name}__"] = _ARITHMETIC_HINT

for _name, _hint in _BLOCKED_METHODS.items():
    _op = f"'{_name}'" if _name.startswith("__") else f"{_name}()"
    setattr(VariantClassCountTable, _name, _blocked_method(_op, _hint))
del _name, _hint, _op
