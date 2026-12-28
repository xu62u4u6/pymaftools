from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests

from .PivotTable import PivotTable

if TYPE_CHECKING:
    from ..plot.ExpressionTablePlot import ExpressionTablePlot

DE_CONTRAST_ATTR = "differential_expression"
"""``feature_metadata.attrs`` key describing the contrast behind the DE columns."""

_DE_METHODS = ("welch", "student", "mann_whitney")
_DE_DATA_SCALES = ("log2", "linear")

# log2 expression tops out near 20-25 (log2 of the largest count or intensity).
_MAX_PLAUSIBLE_LOG2 = 50


def require_de_columns(feature_metadata: pd.DataFrame, caller: str) -> None:
    """Raise an actionable error when the DE result columns are missing."""
    required = ["log2FoldChange", "padj"]
    missing = [col for col in required if col not in feature_metadata.columns]
    if missing:
        raise ValueError(
            f"{caller} needs feature_metadata columns {required}; missing "
            f"{missing}. Run table.differential_expression(group_col, target, "
            "control) for log2/normalized data, or table.deseq2(group_col, "
            "target, control) for raw integer counts."
        )


class ExpressionTable(PivotTable):
    """
    Table for handling RNA expression data.

    Inherits from PivotTable and provides specific functionality for
    gene expression analysis, including cluster-level aggregation.
    """

    @property
    def plot(self) -> "ExpressionTablePlot":
        """Access expression-specific plotting (volcano, PCA, boxplot, etc.).

        Each access returns a new plotter. Keep it in a variable to save or
        summarise the figure afterwards::

            plotter = table.plot
            plotter.volcano()
            plotter.save("volcano.png", summary=True)
        """
        from ..plot.ExpressionTablePlot import ExpressionTablePlot

        return ExpressionTablePlot(self)

    def deseq2(
        self,
        group_col: str,
        target: str,
        control: str,
        **kwargs,
    ) -> None:
        """
        Run DESeq2 differential expression analysis (inplace).

        Results (log2FoldChange, pvalue, padj) are written into
        ``feature_metadata``.

        Parameters
        ----------
        group_col : str
            Column in ``sample_metadata`` that defines the two groups.
        target : str
            The experimental / target group value (numerator).
        control : str
            The control / reference group value (denominator).
        **kwargs
            Extra keyword arguments forwarded to
            ``DeseqDataSet.deseq2()`` (e.g. ``n_cpus=1``).
        """
        self._validate_contrast(group_col, target, control)

        counts_frame = pd.DataFrame(self)
        numeric_counts = counts_frame.apply(pd.to_numeric, errors="coerce")
        if (
            numeric_counts.isna().any().any()
            or (numeric_counts < 0).any().any()
            or not np.equal(numeric_counts, np.floor(numeric_counts)).all().all()
        ):
            raise ValueError(
                "DESeq2 requires non-negative integer counts without missing values. "
                "For log2 or normalized data use "
                "table.differential_expression(group_col, target, control)."
            )

        try:
            from pydeseq2.dds import DeseqDataSet
            from pydeseq2.ds import DeseqStats
        except ImportError as exc:
            raise ImportError(
                "pydeseq2 is required for differential expression analysis. "
                "Install it with: pip install 'pymaftools[expression]'"
            ) from exc

        # Build clean metadata with a safe column name (no spaces)
        metadata = self.sample_metadata[[group_col]].copy()
        label_map = {target: "target", control: "control"}
        metadata["_deseq_group"] = metadata[group_col].map(label_map)
        metadata = metadata.dropna(subset=["_deseq_group"])

        counts = numeric_counts.T.loc[metadata.index].astype(int)

        dds = DeseqDataSet(
            counts=counts,
            metadata=metadata,
            design="~_deseq_group",
        )
        dds.deseq2(**kwargs)

        stat_res = DeseqStats(
            dds,
            contrast=["_deseq_group", "target", "control"],
        )
        stat_res.summary()

        results = stat_res.results_df

        # Write results into feature_metadata
        for col in ["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]:
            if col in results.columns:
                self.feature_metadata[col] = results[col]

        self._record_contrast(
            group_col=group_col,
            target=target,
            control=control,
            method="deseq2",
            data_scale="counts",
            samples=metadata.index,
        )

    def _validate_contrast(self, group_col: str, target: str, control: str) -> None:
        """Check that both groups of a contrast exist in ``sample_metadata``."""
        if group_col not in self.sample_metadata.columns:
            raise ValueError(
                f"Column '{group_col}' not found in sample_metadata. Available "
                f"columns: {list(self.sample_metadata.columns)}. Attach metadata "
                "with `table = table.add_sample_metadata(df)`."
            )
        if target == control:
            raise ValueError("target and control must be different group values.")

        available_groups = list(self.sample_metadata[group_col].dropna().unique())
        missing_groups = [
            group for group in (target, control) if group not in available_groups
        ]
        if missing_groups:
            raise ValueError(
                f"Group value(s) not found in '{group_col}': {missing_groups}. "
                f"Available groups: {available_groups}."
            )

    def _record_contrast(
        self,
        *,
        group_col: str,
        target: str,
        control: str,
        method: str,
        data_scale: str,
        samples: pd.Index,
    ) -> None:
        """Store the contrast and its provenance next to the DE columns."""
        from ..provenance import (
            Provenance,
            attach_provenance,
            sample_universe,
            table_inputs,
        )

        groups = self.sample_metadata.loc[samples, group_col]
        contrast = {
            "group_col": group_col,
            "target": target,
            "control": control,
            "method": method,
            "data_scale": data_scale,
            "n_target": int((groups == target).sum()),
            "n_control": int((groups == control).sum()),
        }
        self.feature_metadata.attrs[DE_CONTRAST_ATTR] = contrast
        attach_provenance(
            self.feature_metadata,
            Provenance(
                analysis="deseq2" if method == "deseq2" else DE_CONTRAST_ATTR,
                parameters=dict(contrast),
                inputs=table_inputs(self),
                sample_universe=sample_universe(samples),
            ),
        )

    def differential_expression(
        self,
        group_col: str,
        target: str,
        control: str,
        method: str = "welch",
        data_scale: str = "log2",
    ) -> "ExpressionTable":
        """
        Test every gene between two groups of log2 or normalized data (inplace).

        Writes ``log2FoldChange``, ``pvalue`` and ``padj`` (Benjamini-Hochberg)
        into ``feature_metadata``, ready for :meth:`find_deg` and
        ``table.plot.volcano()``. All genes are kept. Use :meth:`deseq2` for raw
        integer counts.

        Parameters
        ----------
        group_col : str
            Column in ``sample_metadata`` that defines the two groups. Samples
            in other groups are ignored.
        target : str
            Group with positive ``log2FoldChange`` when expression is higher.
        control : str
            Reference group.
        method : {"welch", "student", "mann_whitney"}, default "welch"
            Two-sided test applied to the log2 values.
        data_scale : {"log2", "linear"}, default "log2"
            Scale of the table. ``"linear"`` (e.g. TPM, CPM) is transformed with
            ``log2(x + 1)`` for the fold change and the test; the table's own
            values are not changed.

        Returns
        -------
        ExpressionTable
            This table (not a copy), so calls can be chained.

        Notes
        -----
        ``log2FoldChange`` is the difference of the group means of the log2
        values. Missing values are left out gene by gene. A gene that cannot be
        tested (fewer than two values in a group, or a t-test on a gene that is
        constant everywhere) keeps its row with ``NaN`` in ``pvalue`` and
        ``padj``. The contrast is stored in
        ``feature_metadata.attrs["differential_expression"]``.

        Examples
        --------
        >>> table.differential_expression("subtype", target="LUSC", control="LUAD")
        >>> table.find_deg(padj=0.05, log2fc=1.0)
        >>> table.plot.volcano(save_path="volcano.png")
        """
        if method not in _DE_METHODS:
            raise ValueError(f"method must be one of {_DE_METHODS}; got {method!r}.")
        if data_scale not in _DE_DATA_SCALES:
            raise ValueError(
                f"data_scale must be one of {_DE_DATA_SCALES}; got {data_scale!r}. "
                "For raw integer counts use table.deseq2(group_col, target, control)."
            )
        self._validate_contrast(group_col, target, control)

        groups = self.sample_metadata[group_col]
        is_target = (groups == target).fillna(False).to_numpy(dtype=bool)
        is_control = (groups == control).fillna(False).to_numpy(dtype=bool)
        for group, members in ((target, is_target), (control, is_control)):
            if members.sum() < 2:
                raise ValueError(
                    f"Group {group!r} has {members.sum()} sample; "
                    "differential_expression() needs at least 2 per group."
                )

        tested = is_target | is_control
        values = (
            pd.DataFrame(self).loc[:, tested].to_numpy(dtype=float, na_value=np.nan)
        )
        if np.isinf(values).any():
            raise ValueError(
                "Expression values contain infinity (often log2(0)). Use "
                "log2(x + 1), or pass the untransformed data with "
                "data_scale='linear'."
            )
        if data_scale == "linear":
            if (values < 0).any():
                raise ValueError(
                    "data_scale='linear' requires non-negative values; negative "
                    "values suggest log-transformed data (data_scale='log2')."
                )
            values = np.log2(values + 1)
        elif (values > _MAX_PLAUSIBLE_LOG2).any():
            warnings.warn(
                f"Values above {_MAX_PLAUSIBLE_LOG2} are implausible on a log2 "
                "scale, so log2FoldChange may be wrong. Pass data_scale='linear' "
                "for TPM/CPM, or use table.deseq2() for raw counts.",
                UserWarning,
                stacklevel=2,
            )

        target_values = values[:, is_target[tested]]
        control_values = values[:, is_control[tested]]
        testable = (np.isfinite(target_values).sum(axis=1) >= 2) & (
            np.isfinite(control_values).sum(axis=1) >= 2
        )
        p_values = np.full(len(self), np.nan)
        with warnings.catch_warnings():
            # Constant genes and all-missing groups yield NaN, as documented.
            warnings.simplefilter("ignore", RuntimeWarning)
            log2_fold_change = np.nanmean(target_values, axis=1) - np.nanmean(
                control_values, axis=1
            )
            if testable.any():
                samples = (target_values[testable], control_values[testable])
                if method == "mann_whitney":
                    result = mannwhitneyu(
                        *samples, alternative="two-sided", axis=1, nan_policy="omit"
                    )
                else:
                    result = ttest_ind(
                        *samples,
                        equal_var=method == "student",
                        axis=1,
                        nan_policy="omit",
                    )
                p_values[testable] = np.ma.filled(result.pvalue, np.nan)

        adjusted_p_values = np.full(len(self), np.nan)
        has_p_value = np.isfinite(p_values)
        if has_p_value.any():
            adjusted_p_values[has_p_value] = multipletests(
                p_values[has_p_value], method="fdr_bh"
            )[1]

        # Columns only DESeq2 writes would otherwise describe a different test.
        previous = self.feature_metadata.attrs.get(DE_CONTRAST_ATTR, {})
        if previous.get("method") == "deseq2":
            self.feature_metadata.drop(
                columns=["baseMean", "lfcSE", "stat"], errors="ignore", inplace=True
            )
        self.feature_metadata["log2FoldChange"] = log2_fold_change
        self.feature_metadata["pvalue"] = p_values
        self.feature_metadata["padj"] = adjusted_p_values
        self._record_contrast(
            group_col=group_col,
            target=target,
            control=control,
            method=method,
            data_scale=data_scale,
            samples=self.columns[tested],
        )
        return self

    def find_deg(
        self,
        padj: float = 0.05,
        log2fc: float = 1.0,
    ) -> pd.DataFrame:
        """
        Filter for differentially expressed genes.

        Run :meth:`differential_expression` (log2/normalized data) or
        :meth:`deseq2` (raw counts) first.

        Parameters
        ----------
        padj : float, default 0.05
            Adjusted p-value threshold.
        log2fc : float, default 1.0
            Absolute log2 fold-change threshold.

        Returns
        -------
        pd.DataFrame
            Filtered subset of ``feature_metadata`` sorted by padj.
        """
        fm = self.feature_metadata
        require_de_columns(fm, "find_deg()")
        mask = (fm["padj"] < padj) & (fm["log2FoldChange"].abs() > log2fc)
        return fm.loc[mask].sort_values("padj")

    def filter_low_expression(self, min_total: int = 10) -> "ExpressionTable":
        """
        Remove genes with low total counts across all samples.

        Parameters
        ----------
        min_total : int, default 10
            Minimum sum of counts across all samples to keep a gene.

        Returns
        -------
        ExpressionTable
            Filtered table with only sufficiently expressed genes.

        Raises
        ------
        TypeError
            If the data is not integer counts.
        """
        if not np.issubdtype(self.values.dtype, np.integer):
            raise TypeError(
                f"Expected integer counts, got {self.values.dtype}. "
                "DESeq2 requires raw counts."
            )
        mask = self.sum(axis=1) >= min_total
        return self.subset(features=mask)

    def to_cluster_table(self, cluster_col: str = "cluster") -> ExpressionTable:
        """
        Aggregate expression values by cluster assignment.

        Groups features (genes) by the specified cluster column in
        ``feature_metadata`` and computes the mean expression per cluster.

        Parameters
        ----------
        cluster_col : str, default "cluster"
            Column name in ``feature_metadata`` containing cluster labels.

        Returns
        -------
        ExpressionTable
            Cluster-level expression table with aggregated metadata.

        Raises
        ------
        ValueError
            If *cluster_col* is not found in ``feature_metadata``.
        """
        if cluster_col not in self.feature_metadata.columns:
            raise ValueError(f"Column '{cluster_col}' not found in feature_metadata.")
        labels = self.feature_metadata[cluster_col]
        included = labels.notna()
        data = pd.DataFrame(self).loc[included]
        cluster_table = ExpressionTable(data.groupby(labels.loc[included]).mean())
        cluster_table.sample_metadata = self.sample_metadata.copy()

        gb = self.feature_metadata.loc[included].groupby(cluster_col)
        cluster_table.feature_metadata["features"] = gb.apply(
            lambda df: list(df.index), include_groups=False
        )
        cluster_table.feature_metadata["features_count"] = (
            cluster_table.feature_metadata["features"].apply(len)
        )
        return cluster_table.rename_index_and_columns()
