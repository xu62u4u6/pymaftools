"""Observed-versus-unobserved state for feature-by-sample matrices."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd
from pandas.api.types import is_bool_dtype


class ObservationMask:
    """Boolean feature-by-sample mask defining valid analysis denominators.

    ``True`` means the feature was observable for that sample and therefore a
    negative value can be interpreted as observed absence. ``False`` means the
    cell was unobserved or excluded and must not enter a frequency denominator.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("ObservationMask data must be a pandas DataFrame.")
        if not data.index.is_unique or not data.columns.is_unique:
            raise ValueError("ObservationMask axes must be unique.")
        if data.isna().any().any() or not all(
            is_bool_dtype(dtype) for dtype in data.dtypes
        ):
            raise TypeError("ObservationMask values must be non-missing booleans.")
        self._data = data.copy()

    @classmethod
    def fully_observed(cls, table) -> "ObservationMask":
        """Create an explicit all-observed mask for a table."""
        return cls(pd.DataFrame(True, index=table.index, columns=table.columns))

    @classmethod
    def from_panels(
        cls,
        features: Iterable[str],
        sample_to_panel: Mapping[str, str] | pd.Series,
        panel_to_genes: Mapping[str, Iterable[str]],
    ) -> "ObservationMask":
        """Build a mask from per-sample sequencing panels.

        A cell is observed (``True``) when the sample's panel covers the
        feature. Panel genes outside ``features`` are ignored.

        Parameters
        ----------
        features : iterable of str
            Ordered, unique feature (gene) IDs; the mask's row index.
        sample_to_panel : Mapping or pd.Series
            Sample ID -> panel name; keys/index become the mask's columns.
        panel_to_genes : Mapping[str, Iterable[str]]
            Panel name -> genes the panel covers.

        Raises
        ------
        KeyError
            A sample's panel is missing from ``panel_to_genes``.
        ValueError
            Duplicate features or samples, or a sample without a panel.
        """
        feature_index = pd.Index(list(features))
        if not feature_index.is_unique:
            duplicated = feature_index[feature_index.duplicated()].unique().tolist()
            raise ValueError(f"features must be unique; duplicated: {duplicated}.")

        panels = (
            sample_to_panel.copy()
            if isinstance(sample_to_panel, pd.Series)
            else pd.Series(dict(sample_to_panel), dtype=object)
        )
        if not panels.index.is_unique:
            duplicated = panels.index[panels.index.duplicated()].unique().tolist()
            raise ValueError(
                f"sample_to_panel sample IDs must be unique; duplicated: {duplicated}."
            )
        if panels.isna().any():
            raise ValueError(
                "sample_to_panel has sample(s) without a panel: "
                f"{panels.index[panels.isna()].tolist()}."
            )

        unknown_panels = sorted(set(panels) - set(panel_to_genes), key=str)
        if unknown_panels:
            raise KeyError(
                f"Panel(s) {unknown_panels} used in sample_to_panel are missing "
                f"from panel_to_genes. Valid panels: {sorted(panel_to_genes, key=str)}."
            )

        coverage = {}
        for panel in panels.unique():
            genes = panel_to_genes[panel]
            if isinstance(genes, str):
                raise TypeError(
                    f"panel_to_genes['{panel}'] is a string; pass a list of "
                    f"genes, e.g. ['{genes}']."
                )
            coverage[panel] = feature_index.isin(list(genes))

        data = pd.DataFrame(
            {sample: coverage[panel] for sample, panel in panels.items()},
            index=feature_index,
            columns=panels.index,
            dtype=bool,
        )
        return cls(data)

    def to_frame(self) -> pd.DataFrame:
        """Return a defensive copy of the mask."""
        return self._data.copy()

    def validate_for(self, table) -> None:
        """Validate exact feature and sample alignment with ``table``."""
        if not self._data.index.equals(table.index):
            raise ValueError(
                "ObservationMask feature index does not match table index."
            )
        if not self._data.columns.equals(table.columns):
            raise ValueError(
                "ObservationMask sample columns do not match table columns."
            )

    def subset(self, *, features=None, samples=None) -> "ObservationMask":
        """Return an axis-aligned subset in the requested order."""
        features = self._data.index if features is None else features
        samples = self._data.columns if samples is None else samples
        return ObservationMask(self._data.loc[features, samples])

    def reindex(self, *, features=None, samples=None) -> "ObservationMask":
        """Reindex the mask, treating newly introduced cells as unobserved."""
        features = self._data.index if features is None else features
        samples = self._data.columns if samples is None else samples
        return ObservationMask(
            self._data.reindex(index=features, columns=samples, fill_value=False)
        )

    def copy(self) -> "ObservationMask":
        """Return an independent copy of the mask."""
        return ObservationMask(self._data)

    def calculate_feature_frequency(self, table) -> pd.Series:
        """Calculate event frequency using only observed cells."""
        self.validate_for(table)
        observed = self._data
        present = pd.DataFrame(table.to_binary_table()).astype(bool)

        impossible = present & ~observed
        if impossible.any().any():
            locations = list(zip(*impossible.to_numpy().nonzero()))
            first_locations = [
                (str(table.index[row]), str(table.columns[column]))
                for row, column in locations[:5]
            ]
            raise ValueError(
                "ObservationMask marks present event(s) as unobserved: "
                f"{first_locations}."
            )

        numerator = (present & observed).sum(axis=1).astype(float)
        denominator = observed.sum(axis=1).astype(float)
        return numerator.divide(denominator.where(denominator > 0))

    def __repr__(self) -> str:
        observed = int(self._data.to_numpy().sum())
        return (
            f"ObservationMask(features={self._data.shape[0]}, "
            f"samples={self._data.shape[1]}, observed_cells={observed})"
        )
