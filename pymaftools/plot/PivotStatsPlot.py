"""
PivotStatsPlot Module

Statistical / exploratory plots for PivotTable objects (PCA, boxplots with
annotations, ...). Named to make clear this is *not* the base for all PivotTable
plotting — the composite oncoplot lives in OncoPlot. Kept separate from the core
PivotTable class.

``PivotTablePlot`` remains importable as a backward-compatible alias (v0.5.0).
"""

from __future__ import annotations

# Standard library imports
from itertools import combinations
from typing import Literal
import warnings

# Third-party imports
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from sklearn.decomposition import PCA
from statannotations.Annotator import Annotator

# Local imports
from .._deprecation import deprecated_alias, warn_deprecated
from .BasePlot import BasePlot, raise_accessor_not_callable


class PivotStatsPlot(BasePlot):
    """
    Statistical / exploratory plots for PivotTable objects.

    Provides one-shot statistical visualizations (PCA, annotated boxplots) plus
    an :meth:`oncoplot` entry point. Inherits from BasePlot for legend management
    and figure saving.

    Parameters
    ----------
    pivot_table : PivotTable
        The PivotTable instance to create plots for.

    Examples
    --------
    >>> # Using property accessor (recommended)
    >>> pivot_table.plot.pca(color_col="subtype")
    >>> pivot_table.plot.boxplot(test_col="TMB")
    >>> # Composite oncoplot via the same accessor
    >>> pivot_table.plot.oncoplot(figsize=(15, 10)).main().add_freq().render()
    """

    def __init__(self, pivot_table):
        """
        Initialize PivotStatsPlot with a PivotTable instance.

        Parameters
        ----------
        pivot_table : PivotTable
            The PivotTable instance to create plots for.
        """
        super().__init__()  # Initialize BasePlot
        self.pivot_table = pivot_table
        self._last_plot_summary: dict[str, object] = {}

    def __call__(self, *args, **kwargs):
        raise_accessor_not_callable(self, "table")

    def save(self, *args, **kwargs) -> None:
        """Save the figure drawn by this plotter; see :meth:`BasePlot.save`.

        ``table.plot`` makes a new plotter on every access, so keep it in a
        variable (``plotter = table.plot``) or pass ``save_path=`` to the plot.
        """
        self._require_figure("save")
        super().save(*args, **kwargs)

    def summary(self, dpi: float | None = None) -> dict[str, object]:
        """Describe the figure drawn by this plotter; see :meth:`BasePlot.summary`."""
        self._require_figure("summary")
        return super().summary(dpi=dpi)

    def _require_figure(self, method: str) -> None:
        if self.fig is None:
            raise RuntimeError(
                f"This plotter has no figure to use with {method}() yet. Every "
                "`table.plot` access makes a new plotter, so keep one: "
                "`plotter = table.plot`, draw with it (e.g. `plotter.boxplot(...)`), "
                f"then call `plotter.{method}(...)`."
            )

    def _plot_summary(self, dpi: float) -> dict[str, object]:
        """Domain summary for :meth:`BasePlot.summary` / ``save(summary=True)``."""
        return dict(self._last_plot_summary)

    def oncoplot(
        self,
        *,
        figsize: tuple = (20, 15),
        cmap: str | dict = "nonsynonymous",
        line_color: str = "white",
        ytick_fontsize: int = 10,
        **kwargs,
    ):
        """Create an :class:`~pymaftools.plot.OncoPlot.OncoPlot` for this table.

        The returned object is empty until tracks are registered and
        :meth:`~pymaftools.plot.OncoPlot.OncoPlot.render` is called; ``save()``
        before ``render()`` raises.

        Parameters
        ----------
        figsize : tuple, default (20, 15)
            Figure size in inches.
        cmap : str or dict, default "nonsynonymous"
            Mutation colour map name from ``ColorManager`` or an explicit
            ``{category: colour}`` dict.
        line_color : str, default "white"
            Cell gridline colour (gridlines thin out automatically for large
            cohorts so cells stay visible).
        ytick_fontsize : int, default 10
            Gene-label font size.
        **kwargs
            Further ``OncoPlot.set_config`` options (``width_ratios``,
            ``height_ratios``, ``wspace``, ``hspace``, ``categorical_columns``,
            ``numeric_columns``).

        Examples
        --------
        Gene selection and frequencies are table operations, done before
        plotting::

            table = table.add_freq().sort_features(by="freq").head(20)
            (table.plot.oncoplot(figsize=(15, 10))
                .main()                      # mutation matrix (required)
                .add_freq()                  # needs table.add_freq() above
                .add_bar("mutations_count", side="top")
                .render()                    # required before save()
                .save("oncoplot.png"))
        """
        from .OncoPlot import OncoPlot

        if "top" in kwargs or "n_genes" in kwargs:
            raise TypeError(
                "oncoplot() does not select genes. Subset the table first, e.g. "
                "`table.add_freq().sort_features(by='freq').head(20).plot.oncoplot()`."
            )
        return OncoPlot(
            self.pivot_table,
            figsize=figsize,
            cmap=cmap,
            line_color=line_color,
            ytick_fontsize=ytick_fontsize,
            **kwargs,
        )

    def somatic_interactions(
        self,
        top: int = 25,
        alpha: float = 0.05,
        figsize: tuple = (8, 7),
        *,
        burden_strata: int | None = None,
        strata_col: str | None = None,
        analysis_unit: Literal["sample", "patient"] = "sample",
    ):
        """Draw the co-occurrence / mutual-exclusivity heatmap.

        Thin wrapper over :func:`pymaftools.plot.wes.plot_somatic_interactions`;
        statistics come from
        :meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`, so
        the figure and the table never disagree.

        Parameters
        ----------
        top : int, default 25
            Number of most frequently mutated genes to test (all unordered pairs).
        alpha : float, default 0.05
            BH-FDR threshold for the ``*`` marks.
        figsize : tuple, default (8, 7)
            Figure size in inches.
        burden_strata, strata_col : optional
            Passed to
            :meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`
            for a burden- and/or subtype-stratified Mantel-Haenszel test.
        analysis_unit : {"sample", "patient"}, default "sample"
            ``"patient"`` merges the samples of each patient before testing; see
            :meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`.

        Returns
        -------
        tuple of (matplotlib.figure.Figure, pandas.DataFrame)
            The figure and the same statistics table as
            :meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`.
        """
        from .wes import plot_somatic_interactions

        fig, stats = plot_somatic_interactions(
            self.pivot_table,
            top=top,
            alpha=alpha,
            figsize=figsize,
            burden_strata=burden_strata,
            strata_col=strata_col,
            analysis_unit=analysis_unit,
            _warning_stacklevel=3,
        )
        self.fig = fig
        self._last_plot_summary = dict(getattr(fig, "pymaftools_summary", {}))
        return fig, stats

    def somatic_interactions_stats(self, top: int = 25, alpha: float = 0.05):
        """Deprecated alias for :meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`.

        .. deprecated:: 0.6.0
            Use :meth:`PivotTable.somatic_interactions`.
        """
        warn_deprecated(
            "PivotTable.plot.somatic_interactions_stats()",
            "PivotTable.somatic_interactions()",
        )
        from .wes import somatic_interactions

        return somatic_interactions(
            self.pivot_table, top=top, alpha=alpha, _warning_stacklevel=3
        )

    def boxplot(
        self,
        data: pd.DataFrame | None = None,
        group_col: str = "subtype",
        test_col: str = "mutations_count",
        palette: str | dict | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
        test: str = "Mann-Whitney",
        comparisons_correction: str | None = None,
        alpha: float = 0.8,
        order: list[str] | None = None,
        fontsize: int = 12,
        rotation: int = 0,
        save_path: str | None = None,
        dpi: int = 300,
        is_paired: bool = False,
        pair_col: str | None = None,
        verbose: bool = False,
        figsize: tuple[float, float] = (10, 6),
        show_points: bool = False,
    ) -> Axes:
        """
        Create boxplot with statistical annotations.

        Creates a boxplot comparing groups with statistical significance testing
        and annotations. Supports pairwise comparisons between all groups using
        various statistical tests.

        Parameters
        ----------
        data : pd.DataFrame, optional
            DataFrame containing the data to plot. If None, uses the PivotTable's
            sample_metadata.
        group_col : str, default "subtype"
            Column name in data to use for grouping samples.
        test_col : str, default "mutations_count"
            Values to plot on the y-axis: a column in data or, when ``data`` is
            None, a feature (row) name of the table such as ``"SBS4"``. A
            ``sample_metadata`` column wins if both exist. Samples with a missing
            feature value are left out.
        palette : str or dict, optional
            Color palette for the boxplot. Can be a seaborn palette name or
            a dictionary mapping group values to colors.
        title : str, optional
            Plot title. If None, auto-generates title from column names.
        xlabel : str, optional
            X-axis label. If None, uses group_col name.
        ylabel : str, optional
            Y-axis label. If None, uses test_col name.
        ax : matplotlib.axes.Axes, optional
            Axes object to plot on. If None, creates new figure and axes.
        test : str, default 'Mann-Whitney'
            Statistical test for pairwise comparisons. Options include:
            'Mann-Whitney', 'Wilcoxon', 't-test_ind', 'Welch', etc.
        comparisons_correction : str, optional
            Method for multiple comparisons correction (e.g., "benjamini-hochberg").
            If None, no correction is applied.
        alpha : float, default 0.8
            Transparency level for boxplot fill colors (0-1).
        order : list of str, optional
            Order of groups on x-axis. If None, uses natural order.
        fontsize : int, default 12
            Font size for axis labels and tick labels.
        rotation : int, default 0
            Rotation angle for x-axis tick labels in degrees.
        save_path : str, optional
            Path to save the figure. Format determined by file extension.
        dpi : int, default 300
            Resolution for saved figure.
        is_paired : bool, default False
            Whether to perform paired statistical tests. When True, requires pair_col.
        pair_col : str, optional
            Column name identifying paired samples. Required when is_paired=True.
        verbose : bool, default False
            Whether to show detailed statistical test output.
        figsize : tuple of float, default (10, 6)
            Figure size when creating a new figure (``ax`` is None).
        show_points : bool, default False
            Overlay every sample as a jittered point. Outlier markers are then
            hidden, since the points already show them.

        Returns
        -------
        matplotlib.axes.Axes
            The axes object containing the plot.

        Notes
        -----
        This method uses statannotations library for statistical annotations.
        P-values are displayed as stars: ``*`` p<0.05, ``**`` p<0.01,
        ``***`` p<0.001. The test name and each pairwise p-value are recorded in
        :meth:`summary` (keep the plotter: ``plotter = table.plot``).

        Examples
        --------
        >>> # Basic boxplot comparing TMB by subtype
        >>> pivot_table.plot.boxplot(
        ...     test_col="TMB",
        ...     group_col="subtype"
        ... )

        >>> # Compare one feature (row) of the table directly
        >>> signature_table.plot.boxplot(
        ...     test_col="SBS4", group_col="subtype", show_points=True
        ... )

        >>> # Custom styling with specific order and colors
        >>> pivot_table.plot.boxplot(
        ...     test_col="MSI",
        ...     group_col="subtype",
        ...     palette={"LUAD": "orange", "ASC": "green", "LUSC": "blue"},
        ...     order=["LUAD", "ASC", "LUSC"],
        ...     title="MSI Score by Cancer Subtype",
        ...     xlabel="Cancer Subtype",
        ...     ylabel="MSI Score",
        ...     rotation=45  # Rotate x-axis labels 45 degrees
        ... )

        >>> # Paired comparison (e.g., before/after treatment)
        >>> pivot_table.plot.boxplot(
        ...     test_col="expression_level",
        ...     group_col="treatment_status",  # "before", "after"
        ...     xlabel="Treatment Status",
        ...     ylabel="Expression Level",
        ...     is_paired=True,
        ...     pair_col="patient_id",  # Column identifying paired samples
        ...     test='Wilcoxon'  # Wilcoxon signed-rank test for paired data
        ... )
        """
        # Use sample_metadata if no data provided
        value_source = "data"
        feature_hint = ""
        if data is None:
            data = self.pivot_table.sample_metadata
            value_source = "sample_metadata"
            if test_col in data.columns:
                pass
            elif test_col in self.pivot_table.index:
                data = data.assign(**{test_col: self._numeric_feature(test_col)})
                value_source = "feature"
            else:
                feature_hint = (
                    f"It is not one of the table's {len(self.pivot_table.index)} "
                    f"features either (e.g. {list(self.pivot_table.index[:5])}). "
                )

        available_cols = list(data.columns)
        for param_name, col_name in [("group_col", group_col), ("test_col", test_col)]:
            if col_name not in data.columns:
                raise ValueError(
                    f"{param_name}={col_name!r} not found in data. "
                    f"Available columns: {available_cols}. "
                    f"{feature_hint if param_name == 'test_col' else ''}"
                    "Attach sample metadata with `table = table.add_sample_metadata(df)`."
                )
        if value_source == "feature":
            data = data.dropna(subset=[test_col])

        # Check paired test requirements
        if is_paired and pair_col is None:
            raise ValueError("pair_col must be specified when is_paired=True")

        if is_paired and pair_col is not None and pair_col not in data.columns:
            raise ValueError(
                f"pair_col={pair_col!r} not found in data. "
                f"Available columns: {available_cols}."
            )

        if ax is None:
            self.fig, ax = plt.subplots(figsize=figsize)
        else:
            self.fig = ax.figure

        if title is None:
            title = f"Boxplot of {test_col} by {group_col}"

        # Prepare data for paired tests if needed
        if is_paired and pair_col is not None:
            # For paired tests, we need to ensure we have complete pairs
            # Group by pair_col and keep only pairs that have both groups
            pair_groups = data.groupby(pair_col)
            valid_pairs = []

            compared_groups = (
                list(order)
                if order is not None
                else list(data[group_col].dropna().unique())
            )
            for pair_id, pair_data in pair_groups:
                observed = pair_data.dropna(subset=[test_col])
                # A paired test matches rows by position within each group, so
                # every kept subject needs exactly one value in every group;
                # otherwise statannotations pairs different subjects.
                counts = observed[group_col].value_counts()
                if all(counts.get(group, 0) == 1 for group in compared_groups):
                    valid_pairs.append(
                        observed[observed[group_col].isin(compared_groups)]
                    )

            if valid_pairs:
                data = (
                    pd.concat(valid_pairs, ignore_index=True)
                    .sort_values([group_col, pair_col], kind="stable")
                    .reset_index(drop=True)
                )
            else:
                print(
                    "Warning: No valid paired samples found. Switching to unpaired test."
                )
                is_paired = False

        gb = data.groupby(group_col)
        if order is None:
            group_pairs = list(combinations(gb.groups.keys(), 2))
        else:
            group_pairs = list(combinations(order, 2))

        ax.set_title(title, fontsize=fontsize)

        # boxplot
        boxplot = sns.boxplot(
            data=data,
            x=group_col,
            y=test_col,
            ax=ax,
            hue=group_col,
            palette=palette,
            order=order,
            showfliers=not show_points,
        )

        # alpha
        for patch in boxplot.patches:
            patch.set_facecolor(
                (
                    patch.get_facecolor()[0],  # R
                    patch.get_facecolor()[1],  # G
                    patch.get_facecolor()[2],  # B
                    alpha,
                )
            )

        groups_list = order if order is not None else list(gb.groups.keys())
        if show_points:
            from . import style

            # A local generator keeps the figure reproducible and leaves the
            # user's global random state alone.
            rng = np.random.default_rng(0)
            for position, group in enumerate(groups_list):
                values = data.loc[data[group_col] == group, test_col].dropna()
                ax.scatter(
                    position + rng.uniform(-0.15, 0.15, len(values)),
                    values,
                    s=14,
                    color=style.TEXT_COLOR,
                    alpha=0.5,
                    linewidths=0,
                    zorder=3,
                )

        # stat: Wilcoxon signed-rank replaces the unpaired default for paired data
        applied_test = "Wilcoxon" if is_paired and test == "Mann-Whitney" else test
        annotator = Annotator(
            ax=ax,
            pairs=group_pairs,
            data=data,
            x=group_col,
            y=test_col,
            order=order,
        )
        annotator.configure(
            test=applied_test,
            comparisons_correction=comparisons_correction,
            text_format="star",
            loc="inside",
            verbose=verbose,
        )
        _, annotations = annotator.apply_and_annotate()

        # xticklabel with sample size
        sample_counts = gb.size().to_dict()
        # Use order if provided, otherwise use natural groupby order
        xticks_labels = [f"{group} (n={sample_counts[group]})" for group in groups_list]
        # Set tick positions first, then labels
        ax.set_xticks(range(len(groups_list)))
        ax.set_xticklabels(xticks_labels, fontsize=fontsize, rotation=rotation)

        # Set axis labels - use custom labels if provided, otherwise use column names
        ax.set_xlabel(xlabel if xlabel is not None else group_col, fontsize=fontsize)
        ax.set_ylabel(ylabel if ylabel is not None else test_col, fontsize=fontsize)

        from . import style

        style.style_axes(ax)

        self._last_plot_summary = {
            "plot_type": "boxplot",
            "group_col": group_col,
            "test_col": test_col,
            "value_source": value_source,
            "test": applied_test,
            "comparisons_correction": comparisons_correction,
            "comparisons": [
                {
                    "groups": [str(struct["label"]) for struct in annotation.structs],
                    "test": annotation.data.test_description,
                    "statistic": float(annotation.data.stat_value),
                    "pvalue": float(annotation.data.pvalue),
                    "significant": bool(annotation.data.is_significant),
                }
                for annotation in annotations
            ],
            "is_paired": bool(is_paired),
            "groups": {str(k): int(v) for k, v in sample_counts.items()},
        }

        # Save figure
        if save_path is not None:
            self.save(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        return ax

    def _numeric_feature(self, feature: str) -> pd.Series:
        """One table row as a numeric per-sample series."""
        values = pd.DataFrame(self.pivot_table).loc[feature]
        if isinstance(values, pd.DataFrame):
            raise ValueError(
                f"Feature {feature!r} appears {len(values)} times in the table; "
                "make feature names unique before plotting it."
            )
        try:
            return pd.to_numeric(values)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Feature {feature!r} holds non-numeric values (e.g. "
                f"{list(values.dropna().unique()[:3])}), so it has no boxplot. "
                "Use a numeric table or a numeric sample_metadata column."
            ) from exc

    plot_boxplot_with_annot = deprecated_alias(
        boxplot,
        "PivotTable.plot.plot_boxplot_with_annot()",
        "PivotTable.plot.boxplot()",
    )

    def pca(
        self,
        color_col: str = "subtype",
        shape_col: str | None = None,
        figsize: tuple[int, int] = (12, 6),
        to_binary: bool = False,
        palette: str | dict[str, str] | None = None,
        alpha: float = 0.8,
        title: str | None = None,
        titlesize: int = 14,
        is_numeric: bool = False,
        save_path: str | None = None,
        fontsize: int = 12,
        width_ratios: tuple[int, int] = (4, 1),
        legend_item_spacing: float = 0.04,
        legend_group_spacing: float = 0.06,
        dpi: int = 300,
        s: int = 60,
    ) -> tuple[pd.DataFrame, np.ndarray, PCA]:
        """
        Plot PCA scatter plot using ColorManager and LegendManager for unified styling.

        This method leverages the full power of ColorManager for color generation
        and LegendManager for consistent legend appearance across all plot types.
        Provides better integration with the overall plotting architecture.
        Supports both categorical and numeric color encoding, with optional shape encoding.

        Parameters
        ----------
        color_col : str, default "subtype"
            Column name for color encoding. Can be categorical or numeric.
        shape_col : str, optional
            Column name for shape encoding. Works with both categorical and numeric color_col.
        figsize : tuple of int, default (12, 6)
            Figure size as (width, height).
        to_binary : bool, default False
            Whether to convert mutation data to binary before PCA.
        palette : str or dict, optional
            Color palette. For categorical: seaborn palette name or color dict.
            For numeric: matplotlib colormap name (e.g., 'viridis', 'plasma').
        alpha : float, default 0.8
            Transparency level for scatter points (0-1).
        title : str, optional
            Plot title. If None, no title is displayed.
        titlesize : int, default 14
            Font size for the title.
        is_numeric : bool, default False
            Whether to treat color_col as numeric data (uses colormap instead of discrete colors).
        save_path : str, optional
            Path to save the figure. Format determined by file extension.
        fontsize : int, default 12
            Font size for axis labels and legend.
        width_ratios : tuple of int, default (4, 1)
            Width ratios for plot and legend subplots.
        legend_item_spacing : float, default 0.04
            Spacing between legend items.
        legend_group_spacing : float, default 0.06
            Spacing between legend groups.
        dpi : int, default 300
            Resolution for saved figure.
        s : int, default 60
            Size of scatter points.

        Returns
        -------
        tuple
            - pca_result_df : pd.DataFrame
                PCA results with PC1, PC2 columns and metadata
            - explained_variance : np.ndarray
                Explained variance ratio for each component
            - pca : sklearn.decomposition.PCA
                Fitted PCA object

        Notes
        -----
        This method uses ColorManager for automatic color generation and LegendManager
        for legend rendering, providing the most consistent styling with other plot
        types in the package.

        For numeric color encoding (is_numeric=True):
        - Uses continuous colormap for color representation
        - Displays colorbar instead of discrete legend
        - Still supports shape encoding via shape_col parameter

        For categorical color encoding (is_numeric=False):
        - Uses discrete colors for each category
        - Displays standard legend with color patches
        - Supports shape encoding for additional dimension

        Examples
        --------
        >>> # Basic PCA plot with categorical colors
        >>> pca_df, variance, pca_obj = pivot_table.plot.pca(
        ...     color_col="subtype"
        ... )

        >>> # PCA with numeric colors and shape encoding
        >>> pca_df, variance, pca_obj = pivot_table.plot.pca(
        ...     color_col="TMB",  # numeric column
        ...     shape_col="subtype",  # categorical shapes
        ...     is_numeric=True,
        ...     palette="viridis"
        ... )

        >>> # PCA with both categorical color and shape encoding
        >>> pca_df, variance, pca_obj = pivot_table.plot.pca(
        ...     color_col="subtype",
        ...     shape_col="sample_type",
        ...     palette={"LUAD": "red", "ASC": "green", "LUSC": "blue"}
        ... )
        """
        from .LegendManager import LegendManager
        from .ColorManager import ColorManager

        # Validate metadata columns before running PCA so typos fail loudly
        # with available columns rather than a cryptic downstream error.
        available_cols = list(self.pivot_table.sample_metadata.columns)
        if color_col not in self.pivot_table.sample_metadata.columns:
            raise ValueError(
                f"Column {color_col!r} not found in sample_metadata. "
                f"Available columns: {available_cols}. "
                "Attach metadata with `table = table.add_sample_metadata(df)`."
            )
        if (
            shape_col is not None
            and shape_col not in self.pivot_table.sample_metadata.columns
        ):
            raise ValueError(
                f"Column {shape_col!r} not found in sample_metadata. "
                f"Available columns: {available_cols}. "
                "Attach metadata with `table = table.add_sample_metadata(df)`."
            )

        # Calculate PCA result
        pca_result_df, explained_variance, pca = self.pivot_table.pca(
            to_binary=to_binary
        )
        pca_result_df[color_col] = self.pivot_table.sample_metadata[color_col]
        if shape_col is not None:
            pca_result_df[shape_col] = self.pivot_table.sample_metadata[shape_col]

        # Create GridSpec layout for PCA plot and legend
        self.fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(1, 2, width_ratios=width_ratios, figure=self.fig)
        ax_pca = self.fig.add_subplot(gs[0])
        ax_legend = self.fig.add_subplot(gs[1])

        # Initialize managers
        legend_manager = LegendManager(ax_legend)
        color_manager = ColorManager()

        # Set up palette/colormap
        if palette is None:
            palette = "viridis" if is_numeric else "Set1"

        # Check if data is actually numeric
        is_actually_numeric = is_numeric and pd.api.types.is_numeric_dtype(
            pca_result_df[color_col]
        )

        # Show warning if user specified is_numeric=True but data is not numeric
        if is_numeric and not is_actually_numeric:
            warnings.warn(
                f"Column '{color_col}' contains non-numeric data but is_numeric=True. "
                "Treating as categorical data instead.",
                UserWarning,
                stacklevel=2,
            )

        if is_actually_numeric:
            # Numeric color encoding with colormap
            if isinstance(palette, dict):
                raise ValueError(
                    "For numeric data, palette should be a colormap name (str), not a dictionary"
                )

            if shape_col is not None:
                # Handle shape encoding with numeric colors
                unique_shapes = pca_result_df[shape_col].unique()
                shape_markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"][
                    : len(unique_shapes)
                ]
                shape_dict = dict(zip(unique_shapes, shape_markers))

                # Plot with both numeric color and shape
                scatter_objects = []
                # One colour scale for every shape group: each scatter call
                # would otherwise rescale to its own min/max while the single
                # colorbar shows only the first group's range.
                color_vmin = pca_result_df[color_col].min()
                color_vmax = pca_result_df[color_col].max()
                for shape_val in unique_shapes:
                    mask = pca_result_df[shape_col] == shape_val
                    subset = pca_result_df[mask]
                    if len(subset) > 0:
                        scatter_obj = ax_pca.scatter(
                            subset["PC1"],
                            subset["PC2"],
                            c=subset[color_col],
                            cmap=palette,
                            vmin=color_vmin,
                            vmax=color_vmax,
                            marker=shape_dict[shape_val],  # type: ignore
                            alpha=alpha,
                            s=s,
                        )
                        scatter_objects.append(scatter_obj)

                # Use the first scatter object for colorbar (they all use the same colormap)
                if scatter_objects:
                    legend_manager.add_numeric_colorbar(
                        legend_name=color_col,
                        scatter_obj=scatter_objects[0],
                        target_ax=ax_pca,
                        label=color_col,
                        orientation="vertical",
                        fraction=0.08,
                        pad=0.02,
                    )

                    # Add shape legend using LegendManager
                    legend_manager.add_shape_legend(
                        shape_col, {str(k): str(v) for k, v in shape_dict.items()}
                    )
                    legend_manager.plot_pca_legends(
                        shape_legend=shape_col,
                        fontsize=fontsize,
                        legend_item_spacing=legend_item_spacing,
                        legend_group_spacing=legend_group_spacing,
                    )
                else:
                    # Hide the legend axis since we're using colorbar on the plot
                    ax_legend.set_visible(False)
            else:
                # No shape encoding, just numeric colors
                scatter = ax_pca.scatter(
                    pca_result_df["PC1"],
                    pca_result_df["PC2"],
                    c=pca_result_df[color_col],
                    cmap=palette,
                    alpha=alpha,
                    s=s,
                )

                # Use LegendManager but modify it to create custom colorbar
                legend_manager.add_numeric_colorbar(
                    legend_name=color_col,
                    scatter_obj=scatter,
                    target_ax=ax_pca,
                    label=color_col,
                    orientation="vertical",
                    fraction=0.08,
                    pad=0.02,
                )
                # Hide the legend axis since we're using colorbar on the plot
                ax_legend.set_visible(False)

        else:
            # Categorical color encoding using ColorManager
            unique_colors = pca_result_df[color_col].unique()

            # Generate colors using ColorManager
            if isinstance(palette, dict):
                # Use provided color mapping directly
                color_palette = palette
            elif isinstance(palette, str):
                # Use ColorManager to generate colors from colormap name
                color_palette = color_manager.generate_cmap_from_list(
                    categories=unique_colors.tolist(), cmap_name=palette, as_hex=True
                )
            else:
                # Fallback to seaborn palette
                colors = sns.color_palette("Set1", len(unique_colors))
                color_palette = {
                    str(cat): color for cat, color in zip(unique_colors, colors)
                }

            # Handle shape encoding
            if shape_col is not None:
                unique_shapes = pca_result_df[shape_col].unique()
                shape_markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"][
                    : len(unique_shapes)
                ]
                shape_dict = dict(zip(unique_shapes, shape_markers))

                # Plot with both color and shape
                for color_val in unique_colors:
                    for shape_val in unique_shapes:
                        mask = (pca_result_df[color_col] == color_val) & (
                            pca_result_df[shape_col] == shape_val
                        )
                        subset = pca_result_df[mask]
                        if len(subset) > 0:
                            ax_pca.scatter(
                                subset["PC1"],
                                subset["PC2"],
                                c=[color_palette.get(str(color_val), "gray")],
                                marker=shape_dict[shape_val],  # type: ignore
                                alpha=alpha,
                                s=60,
                            )

                # Add legends using LegendManager
                # Ensure colors are in hex format for LegendManager
                color_legend_dict = {}
                for val, color in color_palette.items():
                    if isinstance(color, (tuple, list, np.ndarray)):
                        # Convert RGB/RGBA to hex
                        import matplotlib.colors as mcolors

                        color_legend_dict[str(val)] = mcolors.to_hex(color)
                    else:
                        color_legend_dict[str(val)] = str(color)

                legend_manager.add_legend(color_col, color_legend_dict)
                legend_manager.add_shape_legend(
                    shape_col, {str(k): str(v) for k, v in shape_dict.items()}
                )
                legend_manager.plot_pca_legends(
                    color_legend=color_col,
                    shape_legend=shape_col,
                    fontsize=fontsize,
                    legend_item_spacing=legend_item_spacing,
                    legend_group_spacing=legend_group_spacing,
                )

            else:
                # Color only
                for color_val in unique_colors:
                    mask = pca_result_df[color_col] == color_val
                    subset = pca_result_df[mask]
                    if len(subset) > 0:
                        ax_pca.scatter(
                            subset["PC1"],
                            subset["PC2"],
                            c=[color_palette.get(str(color_val), "gray")],
                            alpha=alpha,
                            s=s,
                        )

                # Add color legend using LegendManager
                color_legend_dict = {}
                for val, color in color_palette.items():
                    if isinstance(color, (tuple, list, np.ndarray)):
                        import matplotlib.colors as mcolors

                        color_legend_dict[str(val)] = mcolors.to_hex(color)
                    else:
                        color_legend_dict[str(val)] = str(color)

                legend_manager.add_legend(color_col, color_legend_dict)
                legend_manager.plot_pca_legends(
                    color_legend=color_col, fontsize=fontsize
                )

        # Set PCA plot properties
        if title:
            ax_pca.set_title(title, fontsize=titlesize)
        ax_pca.set_xlabel(
            f"Principal Component 1 ({explained_variance[0] * 100:.2f}%)",
            fontsize=fontsize,
        )
        ax_pca.set_ylabel(
            f"Principal Component 2 ({explained_variance[1] * 100:.2f}%)",
            fontsize=fontsize,
        )

        from . import style

        style.style_axes(ax_pca)

        self._last_plot_summary = {
            "plot_type": "pca",
            "n_samples": int(len(pca_result_df)),
            "to_binary": bool(to_binary),
            "color_col": color_col,
            "shape_col": shape_col,
            "is_numeric": bool(is_actually_numeric),
            "explained_variance_ratio": [float(v) for v in explained_variance],
        }

        # Save figure using BasePlot's save method
        if save_path is not None:
            self.save(save_path, dpi=dpi)

        plt.tight_layout()
        plt.show()
        return pca_result_df, explained_variance, pca

    plot_pca_samples = deprecated_alias(
        pca,
        "PivotTable.plot.plot_pca_samples()",
        "PivotTable.plot.pca()",
    )
