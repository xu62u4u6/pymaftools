"""
ExpressionTablePlot Module

Plotting functionality specific to ExpressionTable objects,
including volcano plots for differential expression results.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.text import Annotation

from .PivotStatsPlot import PivotStatsPlot

# Label positions tried around a marker: distance in points, then direction.
_LABEL_DISTANCES = (5, 9, 14, 20, 28, 38, 50)
_LABEL_ANGLES = (90, 45, 135, 0, 180, 315, 225, 270)


def _overlap_area(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Overlap of one ``(x0, y0, x1, y1)`` box with each row of ``others``."""
    width = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    height = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    return np.clip(width, 0, None) * np.clip(height, 0, None)


def _leader_boxes(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """A leader line as a row of small boxes, for overlap checks."""
    points = start + np.linspace(0, 1, 12)[:, None] * (end - start)
    return np.hstack([points - 0.5, points + 0.5])


def _place_labels(
    ax: Axes,
    labels: list[str],
    points: np.ndarray,
    all_points: np.ndarray,
    marker_radius: float,
    obstacles: list[np.ndarray],
) -> int:
    """Label ``points`` (data coordinates) beside their markers.

    Greedy: every label takes the free position closest to its marker, avoiding
    earlier labels, leader lines, markers, ``obstacles`` (pixel boxes) and the
    axes border. Axis limits must be final. Returns how many labels still
    overlap another label or an obstacle (a crossed leader line is not counted).
    """
    from . import style

    pixels_per_point = ax.figure.dpi / 72
    radius = marker_radius * pixels_per_point
    centres = ax.transData.transform(points)
    all_centres = ax.transData.transform(all_points)
    markers = np.hstack([all_centres - radius, all_centres + radius])
    axes_box = ax.get_window_extent()
    occupied = list(obstacles)
    label_boxes = list(obstacles)
    n_overlapping = 0

    for label, point, centre in zip(labels, points, centres):
        annotation: Annotation = ax.annotate(
            label,
            xy=point,
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            fontstyle="italic",
            color=style.TEXT_COLOR,
            zorder=5,
        )
        extent = annotation.get_window_extent()
        half_size = np.array([extent.width, extent.height]) / 2 + pixels_per_point
        occupied_boxes = np.array(occupied).reshape(-1, 4)

        best = None
        for distance in _LABEL_DISTANCES:
            for angle in np.deg2rad(_LABEL_ANGLES):
                direction = np.array([np.cos(angle), np.sin(angle)]).round(6)
                edge = centre + direction * distance * pixels_per_point
                middle = edge + np.sign(direction) * half_size
                box = np.concatenate([middle - half_size, middle + half_size])
                has_leader = distance > _LABEL_DISTANCES[1]
                leader = _leader_boxes(centre, edge)
                blocked = _overlap_area(box, occupied_boxes).sum()
                if has_leader:
                    blocked += sum(
                        _overlap_area(part, occupied_boxes).sum() for part in leader
                    )
                outside = (
                    max(axes_box.x0 - box[0], 0)
                    + max(box[2] - axes_box.x1, 0)
                    + max(axes_box.y0 - box[1], 0)
                    + max(box[3] - axes_box.y1, 0)
                )
                covered_markers = _overlap_area(box, markers).sum()
                cost = 100 * (blocked + outside) + 10 * covered_markers + distance
                if best is None or cost < best[0]:
                    best = (cost, middle, edge, box, leader, has_leader)
            if best is not None and best[0] <= distance:
                break  # a free position; larger distances only cost more

        _, middle, edge, box, leader, has_leader = best
        n_overlapping += bool(
            _overlap_area(box, np.array(label_boxes).reshape(-1, 4)).any()
        )
        label_boxes.append(box)
        annotation.set_position(tuple((middle - centre) / pixels_per_point))
        occupied.append(box)
        if has_leader:
            ax.annotate(
                "",
                xy=point,
                xytext=tuple((edge - centre) / pixels_per_point),
                textcoords="offset points",
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.6,
                    "color": style.MUTED,
                    "shrinkA": 0,
                    "shrinkB": marker_radius,
                },
                zorder=4,
            )
            occupied.extend(leader)
    return n_overlapping


class ExpressionTablePlot(PivotStatsPlot):
    """
    Plotting functionality for ExpressionTable objects.

    Inherits all PivotStatsPlot methods (PCA, boxplot, etc.) and adds
    expression-specific visualisations such as volcano plots.

    Parameters
    ----------
    expression_table : ExpressionTable
        The ExpressionTable instance to create plots for.
    """

    def volcano(
        self,
        padj: float = 0.05,
        log2fc: float = 1.0,
        top_n: int = 10,
        label_col: str | None = None,
        ax: Optional[Axes] = None,
        figsize: tuple = (8, 6),
        save_path: Optional[str] = None,
        dpi: int = 300,
        symmetric_x: bool = True,
    ) -> Axes:
        """
        Draw a volcano plot of the differential expression results.

        Run ``table.differential_expression(...)`` (log2/normalized data) or
        ``table.deseq2(...)`` (raw counts) first; both write the required
        ``log2FoldChange`` and ``padj`` columns and record the contrast, which
        names the directions in the legend (``Up in LUSC (n=10)``).

        Parameters
        ----------
        padj : float, default 0.05
            Adjusted p-value threshold for significance.
        log2fc : float, default 1.0
            Absolute log2 fold-change threshold.
        top_n : int, default 10
            Number of top DEGs to label.
        label_col : str or None, default None
            Column in ``feature_metadata`` used for gene labels. ``None`` uses
            ``gene_name`` when present, otherwise the feature index.
        ax : Axes, optional
            Matplotlib axes to draw on. Created if *None*.
        figsize : tuple, default (8, 6)
            Figure size when creating a new figure.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default 300
            Resolution for saved figure.
        symmetric_x : bool, default True
            Centre the x-axis on 0 so both directions are drawn to the same
            scale.

        Returns
        -------
        Axes

        Notes
        -----
        Genes without a finite ``padj`` or ``log2FoldChange`` cannot be drawn;
        their number is reported as ``n_not_drawn`` by :meth:`summary`, next to
        ``n_up``, ``n_down``, ``n_ns`` and ``labelled_genes``.
        """
        from ..core.ExpressionTable import DE_CONTRAST_ATTR, require_de_columns
        from . import style
        from .ColorManager import ColorManager

        contrast = self.pivot_table.feature_metadata.attrs.get(DE_CONTRAST_ATTR)
        fm = self.pivot_table.feature_metadata.copy()
        require_de_columns(fm, "volcano()")
        if label_col is not None and label_col not in fm.columns:
            raise ValueError(
                f"label_col {label_col!r} not found in feature_metadata. "
                f"Available columns: {list(fm.columns)}. Pass label_col=None "
                "to use gene_name when available or the feature index."
            )
        if label_col is None and "gene_name" in fm.columns:
            label_col = "gene_name"
        index_labels = fm.index.to_series().astype(str)
        if label_col is None:
            fm["_plot_label"] = index_labels
        else:
            # A gene without a symbol falls back to its ID instead of "nan".
            fm["_plot_label"] = fm[label_col].where(fm[label_col].notna(), index_labels)

        n_genes = len(fm)
        fold_change = fm["log2FoldChange"].astype(float)
        adjusted_p_value = fm["padj"].astype(float)
        fm = fm.loc[np.isfinite(fold_change) & np.isfinite(adjusted_p_value)]
        if fm.empty:
            raise ValueError(
                "volcano() has nothing to draw: no gene has both a finite "
                "log2FoldChange and a finite padj."
            )
        fm["-log10padj"] = -np.log10(fm["padj"].astype(float).clip(lower=1e-300))

        is_up = (fm["padj"] < padj) & (fm["log2FoldChange"] > log2fc)
        is_down = (fm["padj"] < padj) & (fm["log2FoldChange"] < -log2fc)
        is_ns = ~(is_up | is_down)
        n_up, n_down, n_ns = int(is_up.sum()), int(is_down.sum()), int(is_ns.sum())
        up_name = f"Up in {contrast['target']}" if contrast else "Up"
        down_name = f"Up in {contrast['control']}" if contrast else "Down"

        if ax is None:
            self.fig, ax = plt.subplots(figsize=figsize)
        else:
            self.fig = ax.figure

        up_color = ColorManager.FUNCTIONAL_CMAP["Truncating"]  # house red
        marker_size = 28
        for mask, name, color, size, alpha, zorder in (
            (is_ns, f"NS (n={n_ns})", style.MUTED, 10, 0.4, 2),
            (is_down, f"{down_name} (n={n_down})", style.ACCENT, marker_size, 0.9, 3),
            (is_up, f"{up_name} (n={n_up})", up_color, marker_size, 0.9, 3),
        ):
            ax.scatter(
                fm.loc[mask, "log2FoldChange"].astype(float),
                fm.loc[mask, "-log10padj"],
                s=size,
                color=color,
                alpha=alpha,
                edgecolors="white" if size == marker_size else "none",
                linewidths=0.4 if size == marker_size else 0,
                label=name,
                zorder=zorder,
            )

        if symmetric_x:
            limit = 1.12 * max(fm["log2FoldChange"].abs().max(), log2fc)
            if limit > 0:
                ax.set_xlim(-limit, limit)

        # Threshold lines
        threshold_style = {"ls": "--", "lw": 0.8, "color": style.MUTED, "zorder": 1}
        ax.axhline(-np.log10(padj), **threshold_style)
        ax.axvline(log2fc, **threshold_style)
        ax.axvline(-log2fc, **threshold_style)

        ax.set_xlabel("log2 Fold Change")
        if contrast:
            ax.set_xlabel(
                f"log2 Fold Change ({contrast['target']} vs {contrast['control']})"
            )
        ax.set_ylabel("-log10(padj)")
        style.style_axes(ax)
        self.fig.tight_layout()

        # Legend in a strip reserved above the data, so it never covers a gene.
        handles, names = ax.get_legend_handles_labels()
        handles, names = handles[-3:], names[-3:]
        entry_order = [1, 0, 2]  # left-to-right as on the x-axis: down, NS, up
        axes_box = ax.get_window_extent()
        for ncols in (3, 1):
            legend = ax.legend(
                [handles[i] for i in entry_order],
                [names[i] for i in entry_order],
                loc="upper center",
                ncols=ncols,
                fontsize=9,
                frameon=True,
                facecolor="white",
                edgecolor="none",
                framealpha=1,
                borderaxespad=0,
            )
            legend_box = legend.get_window_extent()
            if legend_box.width <= axes_box.width:
                break
        strip = min(legend_box.height / axes_box.height + 0.05, 0.6)
        y_max = max(fm["-log10padj"].max(), -np.log10(padj))
        y_min = -0.02 * y_max
        ax.set_ylim(y_min, y_min + (y_max - y_min) / (1 - strip))

        # Label top genes
        top_genes = fm.loc[~is_ns].nsmallest(max(top_n, 0), "padj")
        labelled_genes = [str(label) for label in top_genes["_plot_label"]]
        n_overlapping = 0
        if labelled_genes:
            coordinates = ["log2FoldChange", "-log10padj"]
            legend_extent = legend.get_window_extent()
            n_overlapping = _place_labels(
                ax,
                labelled_genes,
                top_genes[coordinates].to_numpy(dtype=float),
                fm[coordinates].to_numpy(dtype=float),
                marker_radius=np.sqrt(marker_size) / 2,
                obstacles=[np.array(legend_extent.extents)],
            )

        n_not_drawn = n_genes - len(fm)
        summary_warnings = []
        if n_not_drawn:
            summary_warnings.append(
                f"{n_not_drawn} genes have no finite padj/log2FoldChange and are "
                "not drawn"
            )
        if n_overlapping:
            summary_warnings.append(
                f"{n_overlapping} gene labels overlap; lower top_n or enlarge figsize"
            )
        self._last_plot_summary = {
            "plot_type": "volcano",
            "n_genes": n_genes,
            "n_up": n_up,
            "n_down": n_down,
            "n_ns": n_ns,
            "n_not_drawn": n_not_drawn,
            "labelled_genes": labelled_genes,
            "padj_threshold": float(padj),
            "log2fc_threshold": float(log2fc),
            "contrast": dict(contrast) if contrast else None,
            "warnings": summary_warnings,
        }

        if save_path is not None:
            self.save(save_path, dpi=dpi)

        return ax
