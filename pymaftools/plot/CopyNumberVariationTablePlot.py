"""
CopyNumberVariationTablePlot Module

Plotting functionality specific to CopyNumberVariationTable objects.
Reachable via ``cnv_table.plot``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from ..provenance import attach_provenance, provenance_for_table
from .PivotStatsPlot import PivotStatsPlot
from .style import GRID_COLOR, SEQUENTIAL_CMAP

_BAND_RATIO_CMAPS = {"gain": "Reds", "loss": SEQUENTIAL_CMAP}
_ROW_HEIGHT_IN = 0.32
_MAX_HEIGHT_IN = 40.0
_MIN_ANNOTATED_ROW_IN = 0.15
_MIN_LABEL_SPACING_IN = 0.14


class CopyNumberVariationTablePlot(PivotStatsPlot):
    """
    Plotting interface for CopyNumberVariationTable objects.

    Inherits the shared plotters from :class:`PivotStatsPlot` (``oncoplot``,
    ``pca``, ``boxplot``) and adds CNV-specific
    visualisations.
    """

    def band_ratio(
        self,
        cluster_id: str | None = None,
        mode: Literal["gain", "loss", "both"] = "gain",
        threshold: float = 0.1,
        sample_type: str | None = None,
        subtype_order: list[str] | None = None,
        ax: Axes | Sequence[Axes] | None = None,
        cmap: str | None = None,
        show: bool = True,
        title: str | None = None,
        *,
        group_col: str = "subtype",
        figsize: tuple[float, float] | None = None,
    ) -> pd.DataFrame:
        """Plot gain/loss frequency per cytoband and sample group.

        Values are averaged over the features of each full cytoband
        (``9p21.3``; bands of different chromosomes are never merged). A sample
        counts as gained when its band mean is ``> threshold`` and as lost when
        it is ``< -threshold``. Samples without data in a band are excluded from
        that band's denominator, with a warning.

        Rows run chr1..22, X, Y, with arm p before q and bands in ascending
        number within an arm (the order of
        :meth:`CopyNumberVariationTable.sort_by_chromosome`).

        Cytobands come from a ``cytoband`` column in ``feature_metadata``
        (``9p21.3`` or ``chr9p21.3``) or from ``Chromosome`` + ``Arm`` +
        ``Band``.

        Parameters
        ----------
        cluster_id : str, optional
            Keep only features with this ``feature_metadata["cluster"]`` value.
            By default all features are used.
        mode : {"gain", "loss", "both"}, default "gain"
            Alteration to show; ``"both"`` draws gain and loss side by side with
            the same row order.
        threshold : float, default 0.1
            Non-negative cutoff on the band mean. Values must be centred on 0
            (log2 ratios or GISTIC calls); ``value_scale='absolute_cn'`` raises.
        sample_type : str, optional
            Keep only samples with this ``sample_metadata["sample_type"]``
            value. By default ``"T"`` is selected when that column contains it;
            otherwise all samples are used.
        subtype_order : list of str, optional
            Groups to show, in this order. Default: all groups, sorted.
        ax : matplotlib Axes, or two Axes for ``mode="both"``, optional
            Draw here instead of on a new figure.
        cmap : str, optional
            Colormap. Default: ``"Reds"`` for gain, ``"Blues"`` for loss.
        show : bool, default True
            Call ``plt.show()``. Ignored when ``ax`` is given.
        title : str, optional
            Replaces the default title; the threshold line is kept.
        group_col : str, default "subtype"
            ``sample_metadata`` column that defines the groups.
        figsize : tuple of float, optional
            Size of a new figure in inches. Default: scaled to the number of
            cytobands and groups.

        Returns
        -------
        pd.DataFrame
            Cytoband x group frequencies (0-1; NaN where no sample is
            evaluable). For ``mode="both"`` the columns have two levels, so
            ``result["loss"]`` is the loss table.

        Examples
        --------
        >>> freq = cnv.plot.band_ratio(mode="both", threshold=0.3)
        >>> freq.loc["9p21.3", ("loss", "LUAD")]

        To save the figure, keep the accessor:

        >>> plot = cnv.plot
        >>> freq = plot.band_ratio(mode="both", show=False)
        >>> plot.save("band_ratio.png")
        """
        if mode not in ("gain", "loss", "both"):
            raise ValueError(f"mode must be 'gain', 'loss' or 'both', got {mode!r}.")
        modes = ("gain", "loss") if mode == "both" else (mode,)
        given_axes = None if ax is None else list(np.atleast_1d(ax).ravel())
        if given_axes is not None and len(given_axes) != len(modes):
            raise ValueError(
                f"mode={mode!r} needs {len(modes)} Axes, got {len(given_axes)}. For "
                "mode='both' pass e.g. ax=plt.subplots(1, 2)[1]."
            )

        frequencies, group_sizes = self.pivot_table._cnv_band_ratio(
            cluster_id=cluster_id,
            modes=modes,
            threshold=threshold,
            sample_type=sample_type,
            subtype_order=subtype_order,
            group_col=group_col,
        )
        n_bands = len(frequencies[modes[0]])
        group_labels = [f"{group}\n(n={size})" for group, size in group_sizes.items()]
        column_width = max(
            0.9, 0.12 * max(len(str(group)) for group in group_sizes.index)
        )

        if given_axes is None:
            if figsize is None:
                panel_width = max(2.6, column_width * len(group_sizes)) + 1.1
                figsize = (
                    panel_width * len(modes) + 1.0,
                    min(max(3.2, _ROW_HEIGHT_IN * n_bands + 1.6), _MAX_HEIGHT_IN),
                )
            self.fig, axes = plt.subplots(
                1, len(modes), figsize=figsize, squeeze=False, layout="constrained"
            )
            panels = list(axes.ravel())
        else:
            panels = given_axes
            self.fig = panels[0].figure

        scope = "" if cluster_id is None else f" - Cluster {cluster_id}"
        hidden = []
        for position, (panel, panel_mode) in enumerate(zip(panels, modes)):
            panel_title = f"{panel_mode.capitalize()} Ratio{scope}"
            if title is not None and mode != "both":
                panel_title = title
            hidden = self._draw_band_ratio_panel(
                panel,
                frequencies[panel_mode],
                mode=panel_mode,
                threshold=threshold,
                cmap=cmap or _BAND_RATIO_CMAPS[panel_mode],
                title=panel_title,
                group_col=group_col,
                group_labels=group_labels,
                column_width=column_width,
                label_bands=position == 0,
            )
        if title is not None and mode == "both":
            if given_axes is None:
                self.fig.suptitle(title)
            else:
                panels[0].set_title(f"{title}\n{panels[0].get_title()}")

        result = (
            pd.concat(frequencies, axis=1, names=["mode", group_col])
            if mode == "both"
            else frequencies[mode]
        )
        attach_provenance(
            result,
            provenance_for_table(
                "cnv_band_ratio",
                self.pivot_table,
                {
                    "cluster_id": cluster_id,
                    "mode": mode,
                    "threshold": threshold,
                    "sample_type": sample_type,
                    "subtype_order": subtype_order,
                    "group_col": group_col,
                },
            ),
        )
        self._last_plot_summary = {
            "plot_type": "band_ratio",
            "mode": mode,
            "threshold": threshold,
            "group_col": group_col,
            "groups": {str(group): int(n) for group, n in group_sizes.items()},
            "n_cytobands": n_bands,
            "warnings": hidden,
        }

        if show and given_axes is None:
            plt.show()
        return result

    @staticmethod
    def _draw_band_ratio_panel(
        ax: Axes,
        frequency: pd.DataFrame,
        *,
        mode: str,
        threshold: float,
        cmap: str,
        title: str,
        group_col: str,
        group_labels: list[str],
        column_width: float,
        label_bands: bool,
    ) -> list[str]:
        """Draw one heatmap; return notes on text hidden for lack of space."""
        n_bands, n_groups = frequency.shape
        axes_box = ax.get_window_extent()
        dpi = ax.figure.dpi
        row_height = axes_box.height / dpi / n_bands
        annotate = bool(row_height >= _MIN_ANNOTATED_ROW_IN)
        label_step = max(1, int(np.ceil(_MIN_LABEL_SPACING_IN / row_height)))

        rule = f"> {threshold:g}" if mode == "gain" else f"< -{threshold:g}"
        sns.heatmap(
            frequency,
            ax=ax,
            cmap=cmap,
            vmin=0,
            vmax=1,
            annot=annotate,
            fmt=".0%",
            annot_kws={"fontsize": 9},
            linewidths=0.5 if annotate else 0,
            linecolor="white",
            xticklabels=group_labels,
            yticklabels=False,
            cbar_kws={
                "label": f"{mode.capitalize()} frequency (band mean {rule})",
                "format": PercentFormatter(xmax=1, decimals=0),
            },
        )
        ax.set_facecolor(GRID_COLOR)  # cells without any evaluable sample
        ax.set_title(f"{title}\nthreshold {rule}", fontsize=11)
        ax.set_xlabel(group_col[:1].upper() + group_col[1:])
        crowded = axes_box.width / dpi / n_groups < column_width * 0.8
        ax.tick_params(axis="x", labelrotation=90 if crowded else 0, length=0)

        if label_bands:
            rows = np.arange(0, n_bands, label_step)
            ax.set_yticks(rows + 0.5, frequency.index[rows], rotation=0, fontsize=9)
            ax.set_ylabel("Cytoband")
        else:
            ax.set_ylabel("")

        hidden = []
        if not annotate:
            hidden.append("percentages hidden: too many cytobands for the figure size")
        if label_step > 1:
            hidden.append(f"only every {label_step}th cytoband is labelled")
        return hidden
