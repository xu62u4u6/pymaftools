"""
SignatureTablePlot Module

Plotting functionality specific to SignatureTable objects.
Reachable via ``signature_table.plot``.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from .PivotStatsPlot import PivotStatsPlot


class SignatureTablePlot(PivotStatsPlot):
    """
    Plotting interface for SignatureTable objects.

    Inherits the shared plotters from :class:`PivotStatsPlot` (``oncoplot``,
    ``pca``, ``boxplot``) and adds the
    signature-specific exposure landscape (:meth:`stacked_bar`).

    A :class:`~pymaftools.core.SignatureTable.SignatureTable` is oriented
    signatures (rows) × samples (columns), with each value the activity /
    exposure of that signature in that sample.
    """

    def stacked_bar(
        self,
        *,
        normalize: bool = True,
        ax=None,
        figsize: tuple[float, float] = (20, 6),
        colormap: str = "tab20",
        legend: bool = True,
        width: float = 1.0,
        show_sample_labels: bool | None = None,
        group_col: str | None = None,
        save_path: str | None = None,
        dpi: int = 300,
    ):
        """Per-sample signature exposure as a stacked bar chart.

        Samples run along the x-axis; each bar stacks its signature
        contributions (one colour per signature). This is the canonical
        "signature landscape" view of an exposure matrix.

        Parameters
        ----------
        normalize : bool, default True
            Scale each sample's bar to sum to 1 (relative contributions). When
            False, bars use the raw exposure totals (variable bar heights).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure/axes is created when None.
        figsize : tuple, default (20, 6)
            Figure size, used only when ``ax`` is None.
        colormap : str, default "tab20"
            Matplotlib colormap mapping signatures to colours.
        legend : bool, default True
            Draw the signature legend (placed outside, upper-right).
        width : float, default 1.0
            Bar width passed to the pandas bar plot.
        show_sample_labels : bool, optional
            Force sample names on or off. ``None`` hides them for large cohorts.
        group_col : str, optional
            ``sample_metadata`` column to group samples by. Groups are separated
            by a vertical line and headed with their name and sample count.
            Ordered categoricals keep their order, other values follow first
            appearance; samples without a group come last as "missing".
        save_path : str, optional
            Path to save the figure.
        dpi : int, default 300
            Resolution of the saved figure.

        Returns
        -------
        matplotlib.axes.Axes
            The axes the bars were drawn on.

        Examples
        --------
        >>> signature_table.plot.stacked_bar()                 # relative
        >>> signature_table.plot.stacked_bar(normalize=False)  # raw exposures
        >>> signature_table.plot.stacked_bar(
        ...     group_col="subtype", save_path="signatures.png"
        ... )
        """
        # SignatureTable is signatures × samples; transpose so each row is a
        # sample (a bar) and each column a signature (a stacked segment). Wrap
        # in a plain DataFrame first: PivotTable overrides ``.plot`` with the
        # accessor, which would otherwise shadow pandas' bar plotting.
        df = pd.DataFrame(self.pivot_table).T.astype(float)
        group_sizes: list[tuple[str, int]] = []
        if group_col is not None:
            sample_order, group_sizes = self._group_samples(group_col)
            df = df.iloc[sample_order]
        n_zero_samples = int((df.sum(axis=1) == 0).sum())
        if normalize:
            totals = df.sum(axis=1)
            df = df.div(totals.where(totals != 0, 1), axis=0)

        from matplotlib.colors import to_hex

        from . import style

        # Explicit colour per signature, so the stacked bars and the legend card
        # share one mapping.
        cmap = plt.get_cmap(colormap)
        if isinstance(cmap, ListedColormap) and cmap.N <= 20:
            if len(df.columns) > cmap.N:
                alternative = "a continuous colormap (e.g. 'viridis')"
                if len(df.columns) <= 20:
                    alternative = f"colormap='tab20' or {alternative}"
                warnings.warn(
                    f"Qualitative colormap {colormap!r} provides only {cmap.N} "
                    f"distinct colors for {len(df.columns)} signatures; colors "
                    f"will repeat. Pass {alternative} for distinct colors.",
                    UserWarning,
                    stacklevel=2,
                )
            color_values = [cmap(i % cmap.N) for i in range(len(df.columns))]
        else:
            color_values = cmap(np.linspace(0, 1, len(df.columns)))
        sig_colors = {
            sig: to_hex(color) for sig, color in zip(df.columns, color_values)
        }

        legend_ax = None
        if ax is None:
            self.fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=0.12)
        else:
            self.fig = ax.figure

        df.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[sig_colors[s] for s in df.columns],
            width=width,
            legend=False,
        )
        ax.set_xlabel(f"sample (n={len(df)})")
        ax.set_ylabel("relative exposure" if normalize else "exposure")
        ax.margins(x=0)
        if normalize:
            ax.set_ylim(0, 1)
        style.style_axes(ax)
        style.apply_sample_xticklabels(ax, df.index, show=show_sample_labels)
        if legend and legend_ax is not None:
            style.draw_legend_cards(legend_ax, {"signature": sig_colors})
        elif legend:
            ax.legend(
                title="signature",
                bbox_to_anchor=(1.01, 1),
                loc="upper left",
                frameon=False,
            )
        if group_sizes:
            self._draw_group_headers(ax, group_sizes)

        self._last_plot_summary = {
            "plot_type": "signature_stacked_bar",
            "n_samples": int(len(df)),
            "signatures": [str(signature) for signature in df.columns],
            "normalize": bool(normalize),
            "group_col": group_col,
            "groups": dict(group_sizes),
            "n_zero_exposure_samples": n_zero_samples,
        }
        if save_path is not None:
            self.save(save_path, dpi=dpi)
        return ax

    def _group_samples(
        self, group_col: str
    ) -> tuple[np.ndarray, list[tuple[str, int]]]:
        """Sample positions sorted by group, and each group's ``(name, size)``."""
        metadata = self.pivot_table.sample_metadata
        if group_col not in metadata.columns:
            raise ValueError(
                f"group_col={group_col!r} not found in sample_metadata. Available "
                f"columns: {list(metadata.columns)}. Attach metadata with "
                "`table = table.add_sample_metadata(df)`."
            )
        groups = metadata[group_col]
        if isinstance(groups.dtype, pd.CategoricalDtype):
            codes = groups.cat.codes.to_numpy()
            names = list(groups.cat.categories)
        else:
            codes, names = pd.factorize(groups)
        # Missing groups have code -1; move them after every named group.
        codes = np.where(codes == -1, len(names), codes)
        labels = [str(name) for name in names] + ["missing"]
        sizes = np.bincount(codes, minlength=len(labels))
        order = np.argsort(codes, kind="stable")
        return order, [
            (label, int(size)) for label, size in zip(labels, sizes) if size > 0
        ]

    @staticmethod
    def _draw_group_headers(ax, group_sizes: list[tuple[str, int]]) -> None:
        """Separate sample groups with lines and name them above the axes."""
        from . import style

        headers = []
        dividers = []
        start = 0
        for group, size in group_sizes:
            if start > 0:
                dividers.append(
                    ax.axvline(
                        start - 0.5,
                        ymax=1.05,
                        color=style.TEXT_COLOR,
                        linewidth=1.5,
                        clip_on=False,
                        zorder=5,
                    )
                )
            headers.append(
                ax.text(
                    start + size / 2 - 0.5,
                    1.02,
                    f"{group} (n={size})",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                    color=style.TEXT_COLOR,
                )
            )
            start += size

        # Names wider than their (small) group would run into each other.
        boxes = [header.get_window_extent() for header in headers]
        if any(left.x1 + 4 > right.x0 for left, right in zip(boxes, boxes[1:])):
            for header in headers:
                header.set(rotation=60, ha="left", rotation_mode="anchor")
            for divider in dividers:
                divider.set_ydata([0, 1])  # keep clear of the slanted names
