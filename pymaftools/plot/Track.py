"""Track abstractions for declarative OncoPlot composition.

A ``Track`` owns a strip of the oncoplot aligned to one axis of the main matrix.
Each track knows how to draw itself onto a matplotlib ``Axes`` (:meth:`render`)
and what it contributes to the shared legend (:meth:`legend_entries`).

See ``PLOTTING_REVIEW.md`` ("目標架構") for the full design. Stage 1 introduces
only the abstract :class:`Track` and the :class:`MainMatrixTrack`; the
sample/feature annotation tracks come in later stages.
"""

from __future__ import annotations

import copy
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cm, ticker
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from .ColorManager import ColorManager
from .style import TEXT_COLOR


def _normalize_colorbar(value: str | bool) -> str:
    """Coerce a colorbar placement to ``"inset"`` / ``"legend"`` / ``"off"``.

    Accepts the legacy bool (``True`` → ``"inset"``, ``False`` → ``"off"``).
    """
    if value is True:
        return "inset"
    if value is False:
        return "off"
    if value not in ("inset", "legend", "off"):
        raise ValueError(
            f"colorbar must be 'inset', 'legend', 'off' or bool; got {value!r}"
        )
    return value


def _fit_linewidths(ax: Axes, linewidths: float, shape: tuple[int, int]) -> float:
    """Shrink cell gridlines so they cannot hide the cells they separate.

    ``linewidths`` is in points and is drawn on every cell edge. With many
    samples a cell can be narrower than the gridline itself; a fixed 1 pt white
    line then paints over every cell and the matrix renders **blank** without any
    error (958-sample bundled cohort). The width is capped at 20% of the smaller
    cell side and dropped to 0 once cells are under 2 pt, so small cohorts keep
    their exact look and large cohorts stay visible.
    """
    if not linewidths:
        return linewidths
    nrows, ncols = max(int(shape[0]), 1), max(int(shape[1]), 1)
    fig = ax.get_figure()
    if fig is None:
        return linewidths
    bbox = ax.get_position()
    fig_w_in, fig_h_in = fig.get_size_inches()
    cell_pt = min(
        bbox.width * fig_w_in * 72 / ncols, bbox.height * fig_h_in * 72 / nrows
    )
    if cell_pt < 2:
        return 0.0
    return min(float(linewidths), 0.2 * cell_pt)


def draw_categorical_heatmap(
    table,
    category_cmap,
    ax=None,
    fig_size=(10, 6),
    unknown_color="white",
    linecolor="white",
    **kwargs,
):
    """Draw a categorical heatmap and return ``(fig, ax, legend_info)``.

    Implementation shared by :class:`MainMatrixTrack` and (from Stage 2) the
    annotation tracks. Moved verbatim from ``OncoPlot.categorical_heatmap``,
    which now delegates here so external callers keep working.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=fig_size)
    else:
        fig = ax.get_figure()
    category_to_index = {k: i for i, k in enumerate(category_cmap.keys())}
    table_mapped = table.map(lambda x: category_to_index.get(x, len(category_cmap)))
    has_unknown = table.map(lambda x: x not in category_cmap).any().any()

    color_list = list(category_cmap.values())
    if has_unknown:
        color_list.append(unknown_color)
    cmap = ListedColormap(color_list)

    if "linewidths" in kwargs:
        kwargs["linewidths"] = _fit_linewidths(ax, kwargs["linewidths"], table.shape)

    # plot heatmap
    sns.heatmap(
        table_mapped, cmap=cmap, cbar=False, ax=ax, linecolor=linecolor, **kwargs
    )

    # prepare legend info
    legend_info = list(category_cmap.items())
    if has_unknown:
        legend_info.append(("Unknown", unknown_color))

    return fig, ax, legend_info


class Track(ABC):
    """Abstract strip of an oncoplot aligned to one axis of the main matrix."""

    side: str = "main"
    """str: ``"main"`` for the central matrix; ``"top"``/``"bottom"`` align to
    samples (columns); ``"left"``/``"right"`` align to features (rows)."""
    size: float = 1.0
    """float: Relative thickness of the track's slot in the derived layout."""

    @abstractmethod
    def render(self, ax: Axes) -> Axes:
        """Draw this track onto ``ax``."""

    def legend_entries(self) -> dict[str, dict] | None:
        """Return ``{legend_name: {category: color}}`` contributed to the
        shared legend, or ``None`` if this track has no legend."""
        return None

    def subset(self, feat=None, samp=None) -> "Track":
        """Return a copy restricted to the given feature / sample integer
        positions, for grouped (sectioned) rendering. ``feat``/``samp`` are
        position arrays over the matrix rows / columns, or None for all.
        Overridden by tracks that hold axis-aligned data."""
        return self


class MainMatrixTrack(Track):
    """Main mutation heatmap (categorical variant matrix).

    Owns every drawing parameter that ``OncoPlot.mutation_heatmap`` used to
    apply inline, so that method can stay a thin wrapper around this track.
    """

    side = "main"

    def __init__(
        self,
        table: pd.DataFrame,
        cmap_dict: dict,
        *,
        linecolor: str = "white",
        linewidths: float = 1,
        show_frame: bool = False,
        n: int = 3,
        yticklabels: bool = True,
        ytick_fontsize: int = 10,
        show_ylabel: bool = False,
        show_all_categories: bool = False,
    ) -> None:
        self.table = table
        self.cmap_dict = self._colour_every_class(table, cmap_dict)
        self.linecolor = linecolor
        self.linewidths = linewidths
        self.show_frame = show_frame
        self.n = n
        self.yticklabels = yticklabels
        self.ytick_fontsize = ytick_fontsize
        self.show_ylabel = show_ylabel
        self.show_all_categories = show_all_categories
        mask = getattr(table, "observation_mask", None)
        self.observed = None if mask is None else mask.to_frame()

    @classmethod
    def _colour_every_class(cls, table: pd.DataFrame, cmap_dict: dict) -> dict:
        """Extend ``cmap_dict`` with the classes in ``table`` it does not name.

        A mutated cell without a colour would be drawn white, exactly like wild
        type. Blank cells and numbers are not class names, and the copy-number
        map leaves the neutral state out on purpose.
        """
        if cmap_dict.keys() == ColorManager.CNV_CMAP.keys():
            return cmap_dict
        classes = [
            label
            for label in pd.unique(table.to_numpy().ravel())
            if isinstance(label, (str, bool, np.bool_)) and label not in cls._WILDTYPE
        ]
        return ColorManager().extend_cmap(cmap_dict, classes)

    def render(self, ax: Axes) -> Axes:
        _fig, ax, _legend_info = draw_categorical_heatmap(
            table=self.table,
            category_cmap=self.cmap_dict,
            ax=ax,
            linecolor=self.linecolor,
            linewidths=self.linewidths,
            vmin=0,  # ensure mapping uses full range
            vmax=len(self.cmap_dict),
        )
        self._draw_not_assessed(ax)

        ax.set_xticks([])
        ax.set_xlabel("")
        if not self.show_ylabel:
            ax.set_ylabel("")
        if self.yticklabels:
            ax.set_yticks([i + 0.5 for i in range(len(self.table.index))])
            ax.set_yticklabels(
                self.table.index, rotation=0, fontsize=self.ytick_fontsize
            )
        else:
            ax.set_yticks([])

        # Show frame every `n` columns
        if self.show_frame:
            for i in range(0, len(self.table.columns), self.n):
                rect = Rectangle(
                    (i, -0.5),  # x, y
                    self.n,  # width
                    len(self.table) + 1,  # height
                    linewidth=1,
                    edgecolor="lightgray",
                    facecolor="none",
                )
                ax.add_patch(rect)
        return ax

    def _unobserved_cells(self) -> np.ndarray:
        if self.observed is None:
            return np.zeros(self.table.shape, dtype=bool)
        observed = self.observed.reindex(
            index=self.table.index, columns=self.table.columns, fill_value=True
        )
        return ~observed.to_numpy(dtype=bool)

    def _draw_not_assessed(self, ax: Axes) -> None:
        """Hatch cells the ObservationMask marks unobserved (not sequenced),
        keeping them visually distinct from both solid-grey Missense_Mutation
        and white observed wild-type."""
        rows, cols = np.nonzero(self._unobserved_cells())
        lw = _fit_linewidths(ax, self.linewidths, self.table.shape)
        for row, col in zip(rows, cols):
            ax.add_patch(
                Rectangle(
                    (col, row),
                    1,
                    1,
                    facecolor=ColorManager.NOT_ASSESSED_COLOR,
                    edgecolor=ColorManager.NOT_ASSESSED_HATCH_COLOR,
                    hatch=ColorManager.NOT_ASSESSED_HATCH,
                    linewidth=0,
                )
            )
            if lw > 0:
                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        facecolor="none",
                        edgecolor=self.linecolor,
                        linewidth=lw,
                    )
                )

    # wild-type / no-mutation sentinels never worth a legend entry. Note the
    # matrix stores boolean ``False`` for wild-type while the cmap keys it as the
    # string ``"False"`` — exclude both. (PLOTTING_REVIEW P1#4)
    _WILDTYPE = frozenset({False, "False", "", None})

    def legend_entries(self) -> dict[str, dict]:
        if self.show_all_categories:
            legend = dict(self.cmap_dict)
            if self._unobserved_cells().any():
                legend["Not assessed"] = dict(ColorManager.NOT_ASSESSED_STYLE)
            return {"Mutation": legend}

        # Default: only categories that actually occur in the matrix and are not
        # wild-type. Because the matrix uses boolean False (not the string
        # "False"), "key present in data" already drops wild-type and every cmap
        # category absent from this cohort; the sentinel set is a belt-and-braces.
        present = set(pd.unique(self.table.values.ravel()))
        legend = {
            k: v
            for k, v in self.cmap_dict.items()
            if k in present and k not in self._WILDTYPE
        }
        if self._unobserved_cells().any():
            legend["Not assessed"] = dict(ColorManager.NOT_ASSESSED_STYLE)
        return {"Mutation": legend}

    def subset(self, feat=None, samp=None) -> "MainMatrixTrack":
        new = copy.copy(self)
        table = self.table
        if feat is not None:
            table = table.iloc[feat]
        if samp is not None:
            table = table.iloc[:, samp]
        new.table = table
        if self.observed is not None:
            new.observed = self.observed.reindex(
                index=table.index, columns=table.columns
            )
        return new


class NumericMatrixTrack(Track):
    """Continuous main matrix (e.g. CNV log2 ratios).

    Drawn as a heatmap with a colorbar instead of categorical swatches. The
    colorbar is its legend, so ``legend_entries`` is None. ``render`` draws a
    compact inset colorbar (the declarative path); the legacy freq-column
    colorbar lives in :meth:`draw_colorbar` for the eager ``numeric_heatmap``.
    """

    side = "main"

    def __init__(
        self,
        table: pd.DataFrame,
        *,
        cmap: str = "Blues",
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric: bool = False,
        yticklabels: bool = True,
        annot: bool = False,
        fmt: str = ".2f",
        ytick_fontsize: int = 10,
        linewidths: float = 1,
        show_ylabel: bool = False,
        cbar: bool = True,
    ) -> None:
        self.table = table
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.symmetric = symmetric
        self.yticklabels = yticklabels
        self.annot = annot
        self.fmt = fmt
        self.ytick_fontsize = ytick_fontsize
        self.linewidths = linewidths
        self.show_ylabel = show_ylabel
        self.cbar = cbar
        self._vmin: float | None = None
        self._vmax: float | None = None

    def render(self, ax: Axes) -> Axes:
        table = self.table
        vmin, vmax = self.vmin, self.vmax
        if vmin is None and vmax is None:
            if self.symmetric:
                vextreme = max(abs(table.min().min()), abs(table.max().max()))
                vmin, vmax = -vextreme, vextreme
            else:
                vmin = table.min().min()
                vmax = table.max().max()
        elif vmin is None or vmax is None:
            raise ValueError("Both vmin and vmax must be specified.")
        # No seaborn ``center``: with an asymmetric vmin/vmax it squeezes the
        # data into half of the colormap while the colorbar (plain Normalize)
        # shows the full range, so cell colours disagreed with the colorbar.
        center = None

        sns.heatmap(
            table,
            ax=ax,
            cmap=self.cmap,
            cbar=False,
            vmin=vmin,
            vmax=vmax,
            center=center,
            yticklabels=self.yticklabels,
            annot=self.annot,
            fmt=self.fmt,
            linewidths=_fit_linewidths(ax, self.linewidths, table.shape),
        )
        ax.set_xticks([])
        ax.set_xlabel("")
        if not self.show_ylabel:
            ax.set_ylabel("")
        if self.yticklabels:
            ax.set_yticks([i + 0.5 for i in range(len(table.index))])
            ax.set_yticklabels(table.index, rotation=0, fontsize=self.ytick_fontsize)

        self._vmin, self._vmax = vmin, vmax
        if self.cbar:
            cax = ax.inset_axes([1.01, 0.0, 0.015, 1.0])
            cbar = ax.figure.colorbar(
                cm.ScalarMappable(norm=Normalize(vmin, vmax), cmap=self.cmap),
                cax=cax,
                ticks=[vmin, vmax],
            )
            cbar.ax.tick_params(labelsize=7, length=2, width=0.5)
            for spine in cbar.ax.spines.values():
                spine.set_visible(False)
        return ax

    def draw_colorbar(self, cax: Axes):
        """Legacy freq-column colorbar (used by the eager ``numeric_heatmap`` so
        its output stays byte-identical). Must be called after :meth:`render`."""
        vmin, vmax = self._vmin, self._vmax
        cbar = cax.figure.colorbar(
            cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=self.cmap),
            cax=cax,
            ticks=np.linspace(vmin, vmax, 5),
            shrink=0.5,
        )
        cbar.ax.set_aspect(18)
        for spine in cbar.ax.spines.values():
            spine.set_visible(False)
        cbar.ax.tick_params(labelsize=10, length=6, width=1)
        if self.yticklabels:
            cbar.ax.yaxis.set_tick_params(color="gray", labelcolor="black")
            if max(abs(vmin), abs(vmax)) < 0.01 or max(abs(vmin), abs(vmax)) > 1000:
                cbar.ax.yaxis.set_major_formatter(
                    ticker.ScalarFormatter(useMathText=True)
                )
            else:
                cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        return cbar

    def subset(self, feat=None, samp=None) -> "NumericMatrixTrack":
        new = copy.copy(self)
        table = self.table
        if feat is not None:
            table = table.iloc[feat]
        if samp is not None:
            table = table.iloc[:, samp]
        new.table = table
        return new


def _median_text(value: float) -> str:
    """``10.0`` -> ``"10"``, ``10.5`` -> ``"10.5"``; a small median keeps two
    significant digits, because ``"0.0"`` would read as zero."""
    if float(value).is_integer():
        return f"{value:.0f}"
    return f"{value:.1f}" if abs(value) >= 0.05 else f"{value:.2g}"


class BarTrack(Track):
    """Bar strip aligned to one matrix axis; single-series or stacked.

    ``side`` in ``("top", "bottom")`` is sample-aligned and draws vertical bars
    (``ax.bar``); ``("left", "right")`` is feature-aligned and draws horizontal
    bars (``ax.barh``). ``grow`` controls direction: ``"out"`` (default) grows
    *away* from the matrix, ``"in"`` toward it.

    ``data`` is normalized to an internal ``frame`` whose rows are axis
    positions (samples or features, in matrix order) and whose columns are
    stack categories (column order = stack / legend order):

    - a 1-D input (Series / ndarray) becomes a single-column frame — a single
      series drawn in ``color`` with no legend;
    - a DataFrame stacks its columns, coloured by ``cmap`` (which also drives
      the legend), e.g. ``sample_metadata[["tmb_Truncating", ...]]``.

    Each track's value axis ends at its own largest bar, so equal lengths in
    two tracks mean different values. Give tracks that are meant to be compared
    the same ``unit`` (any text, e.g. ``"%"``): an ``OncoPlot`` then draws them
    on one scale, whether they sit side by side or mirrored around the matrix
    (use the same ``size`` too, so the scale is also equally long on paper).
    Tracks with different units keep separate scales. ``vmax`` fixes the end of
    the value axis, for tracks sharing the unit as well; it must not be smaller
    than the largest bar.

    ``bar_value=True`` writes the value at the end of each bar of a single
    series; ``value_format`` turns a value into that text, e.g.
    ``"{:.0f}%".format``.

    ``scale="log"`` keeps small bars readable next to a long tail (e.g. TMB).
    Bar length is ``log(1 + value)`` and the ticks show the original values. A
    plain log axis has no place for 0; here 0 is the labelled baseline and a
    value of 1 is visibly above it. The drawn label ends in ``(log)``. Only a
    single series of non-negative values can be drawn this way.

    ``show_median=True`` (top and bottom tracks) draws a dashed line at the
    median bar total, labelled e.g. ``Median: 10``. In a grouped ``OncoPlot``
    every sample group gets its own median. Samples without a value are left
    out. ``median_format`` turns the median into text, e.g. ``"{:.2f}".format``.
    """

    side = "top"

    def __init__(
        self,
        data,
        label: str | None = None,
        *,
        side: str = "top",
        cmap: dict | None = None,
        color: str = "gray",
        grow: str = "out",
        bar_value: bool = False,
        value_format: Callable[[float], str] = "{:.1f}".format,
        fontsize: int = 6,
        ylabel_size: int = 8,
        size: float = 1.0,
        unit: str | None = None,
        vmax: float | None = None,
        scale: str = "linear",
        show_legend: bool = True,
        show_median: bool = False,
        median_format: Callable[[float], str] | None = None,
    ) -> None:
        if show_median and side not in ("top", "bottom"):
            raise ValueError(
                f"show_median=True needs a sample-aligned track, side='top' or "
                f"'bottom'; got side={side!r}."
            )
        if grow not in ("out", "in"):
            raise ValueError(f"grow must be 'out' or 'in'; got {grow!r}")
        if scale not in ("linear", "log"):
            raise ValueError(f"scale must be 'linear' or 'log'; got {scale!r}")
        self.frame = self._as_frame(data)
        self.label = label
        self.scale = scale
        if scale == "log":
            self._require_log_drawable()
        self.side = side
        self.cmap = cmap
        self.color = color
        self.grow = grow
        self.bar_value = bar_value
        self.value_format = value_format
        self.fontsize = fontsize
        self.ylabel_size = ylabel_size
        self.size = size
        # grouped rendering draws one sliced copy per section; only the first
        # keeps the value label (OncoPlot toggles this on the sliced copies).
        self.show_label = True
        self.unit = unit
        self.vmax = vmax
        self.show_legend = show_legend
        self.show_median = show_median
        self.median_format = median_format or _median_text
        # Pinned value-axis max (set by OncoPlot._pin_bar_scales so same-unit
        # tracks and the sliced sections of one track share one scale).
        self._shared_max: float | None = None
        if vmax is not None:
            largest = self._largest_bar()
            if not (np.isfinite(vmax) and vmax > 0 and vmax >= largest):
                raise ValueError(
                    f"vmax={vmax!r} would cut off bars of BarTrack {label!r}: its "
                    f"largest bar is {largest:g}. Pass a positive vmax of at least "
                    "that, or omit vmax to fit the data."
                )

    def _require_log_drawable(self) -> None:
        """Raise for data whose bars would mislead or fail on a log axis."""
        if self.frame.shape[1] > 1:
            raise ValueError(
                f"BarTrack {self.label!r} stacks {self.frame.shape[1]} series; on a "
                "log axis segment lengths would not reflect their values. Draw the "
                "total instead, BarTrack(data.sum(axis=1), label, scale='log'), or "
                "keep the stack with scale='linear'."
            )
        values = self.frame.to_numpy(dtype=float)
        negative = values[values < 0]
        if len(negative):
            raise ValueError(
                f"BarTrack {self.label!r} has {len(negative)} negative value(s) "
                f"(lowest {negative.min():g}), which a log axis cannot show. Use "
                "scale='linear', or pass non-negative values such as data.abs()."
            )

    @staticmethod
    def _as_frame(data) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, pd.Series):
            return data.to_frame()
        return pd.DataFrame({"value": np.asarray(data)})

    @property
    def values(self) -> np.ndarray:
        """Backward-compatible 1-D view: the per-position stacked total."""
        return self.frame.sum(axis=1).to_numpy()

    def median(self) -> float:
        """Median bar total; positions without any value are left out."""
        totals = self.frame.astype(float).sum(axis=1, min_count=1).dropna()
        return float(totals.median()) if len(totals) else float("nan")

    @property
    def title(self) -> str:
        """Label as drawn; a log axis says so, since a thin track may have room
        for two ticks only, which would read as a linear axis."""
        return f"{self.label} (log)" if self.scale == "log" else f"{self.label}"

    def _largest_bar(self) -> float:
        """Largest stacked total, counting missing segments as 0."""
        if not len(self.frame):
            return 0.0
        return float(np.nansum(self.frame.to_numpy(dtype=float), axis=1).max())

    def _median_label_headroom(self, largest: float) -> float:
        """Expand the auto linear axis limit when tall right-edge bars or a high
        median would collide with the top-right ``Median: ...`` label."""
        if (
            not self.show_median
            or self.scale != "linear"
            or self.side not in ("top", "bottom")
            or largest <= 0
        ):
            return largest
        totals = np.nansum(self.frame.to_numpy(dtype=float), axis=1)
        if not len(totals):
            return largest
        tail_n = max(1, int(np.ceil(len(totals) * 0.25)))
        tail_max = float(np.max(totals[-tail_n:]))
        median = self.median()
        med_val = 0.0 if np.isnan(median) else median
        if max(tail_max, med_val) > 0.50 * largest:
            return largest * 2.1
        return largest

    def _axis_max(self) -> float:
        """End of the value axis: pinned scale, else ``vmax``, else the data."""
        limit = self._shared_max if self._shared_max is not None else self.vmax
        if limit is None:
            limit = self._median_label_headroom(self._largest_bar())
        return limit if limit > 0 else 1.0

    def render(self, ax: Axes) -> Axes:
        frame = self.frame
        n = len(frame)
        pos = np.arange(n)
        horizontal = self.side in ("left", "right")
        edge_kwargs = (
            {"edgecolor": "white"} if n <= 50 else {"edgecolor": "none", "linewidth": 0}
        )

        # Below ~20 px per bar the 5% gap rounds to a full white pixel every few
        # bars; next to tall log bars that looks like samples with a value of 0.
        thickness = 1.0 if self.scale == "log" and n > 50 else 0.95

        offset = np.zeros(n)
        nan_examples: list[str] = []
        nan_count = 0
        for col in frame.columns:
            vals = frame[col].to_numpy(dtype=float)
            nan_mask = np.isnan(vals)
            if nan_mask.any():
                nan_count += int(nan_mask.sum())
                if len(nan_examples) < 3:
                    for idx in frame.index[nan_mask]:
                        if len(nan_examples) >= 3:
                            break
                        label = f"{idx}:{col}" if frame.shape[1] > 1 else str(idx)
                        nan_examples.append(label)
            plot_vals = np.where(nan_mask, 0.0, vals)
            color = self.cmap.get(col, self.color) if self.cmap else self.color
            if horizontal:
                ax.barh(
                    pos,
                    plot_vals,
                    left=offset,
                    height=thickness,
                    color=color,
                    **edge_kwargs,
                )
            else:
                ax.bar(
                    pos,
                    plot_vals,
                    bottom=offset,
                    width=thickness,
                    color=color,
                    **edge_kwargs,
                )
            offset = offset + plot_vals

        if nan_count:
            track_name = self.label or "BarTrack"
            warnings.warn(
                f"BarTrack {track_name!r} contains {nan_count} NaN value(s) "
                f"(examples: {nan_examples}); rendering missing values at height 0 "
                "so non-missing bars remain visible.",
                UserWarning,
                stacklevel=2,
            )

        vmax = self._axis_max()
        grows_left = (self.side == "left") == (self.grow == "out")

        if self.bar_value:
            all_nan = frame.isna().all(axis=1).to_numpy()
            totals = offset
            for i, value in enumerate(totals):
                if all_nan[i]:
                    continue
                if horizontal:
                    # Written past the bar's end, on whichever side it grows to.
                    ax.text(
                        value,
                        i,
                        self.value_format(value),
                        ha="right" if grows_left else "left",
                        va="center",
                        fontsize=self.fontsize,
                    )
                else:
                    ax.text(
                        i,
                        value,
                        self.value_format(value),
                        ha="center",
                        fontsize=self.fontsize,
                    )

        if horizontal:
            # position axis = y, pinned to matrix rows (row 0 on top)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks([])
            # value axis = x; "out" grows away from the matrix (left side mirrors)
            ax.set_xlim(vmax, 0) if grows_left else ax.set_xlim(0, vmax)
            value_spine = "bottom"
        else:
            # position axis = x, aligned to matrix columns
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_xticks([])
            # value axis = y; "out" grows up for top, down for bottom
            invert = (self.side == "bottom") == (self.grow == "out")
            ax.set_ylim(vmax, 0) if invert else ax.set_ylim(0, vmax)
            value_spine = "left"

        if self.scale == "log":
            self._apply_log_axis(ax, vmax, horizontal)
        if self.show_median:
            self._draw_median(ax)

        # Value label on the track's OUTWARD edge (away from the matrix), so it
        # never intrudes into the heatmap or collides with another track's label
        # at a shared corner. A bottom track's outward edge is below it (xlabel);
        # the others read fine as a top title (their matrix side is up/left/right).
        if self.label and self.show_label:
            if self.side == "bottom":
                ax.set_xlabel(self.title, fontsize=self.ylabel_size)
            else:
                ax.set_title(self.title, fontsize=self.ylabel_size)

        # Frameless house style: keep only a light value-axis spine and a
        # transparent background so adjacent track ticks are never occluded.
        ax.patch.set_visible(False)
        for name, spine in ax.spines.items():
            spine.set_visible(name == value_spine)
        ax.spines[value_spine].set_color("#444444")
        ax.spines[value_spine].set_linewidth(0.8)
        ax.tick_params(labelsize=self.fontsize, length=2, width=0.5)
        return ax

    def _draw_median(self, ax: Axes) -> None:
        """Dashed line at the median, labelled in the right corner away from
        the matrix. If the line crosses that corner, the label goes just inside
        the line; in a track too thin for that, the line ends at the label."""
        median = self.median()
        if np.isnan(median):
            return
        # In data coordinates: a log axis applies log1p to the position itself.
        line = ax.axhline(
            median,
            color=TEXT_COLOR,
            linestyle="--",
            linewidth=0.9,
            alpha=0.85,
            zorder=5,
            clip_on=False,  # a median of 0 lies on the edge of the axes
        )
        upward = not ax.yaxis_inverted()
        edge, inward = (1.0, -1) if upward else (0.0, 1)
        text = self.median_format(median)
        label = ax.annotate(
            f"Median: {text}",
            xy=(1.0, edge),
            xycoords="axes fraction",
            xytext=(-1, inward),
            textcoords="offset points",
            ha="right",
            va="top" if upward else "bottom",
            multialignment="right",
            fontsize=self.fontsize,
            color=TEXT_COLOR,
            zorder=6,
            path_effects=[withStroke(linewidth=2, foreground="white")],
        )
        # A narrow sample group has no room for one line: break it, then keep
        # only the number, so that the label stays off the next group.
        for shorter in (f"Median:\n{text}", text):
            if label.get_window_extent().width <= ax.bbox.width:
                break
            label.set_text(shorter)

        point = ax.figure.dpi / 72
        line_px = ax.transData.transform((0, median))[1]
        box = label.get_window_extent()
        if box.y0 - point < line_px < box.y1 + point:
            edge_px = ax.bbox.y1 if upward else ax.bbox.y0
            to_line = abs(edge_px - line_px) / point
            below = to_line + 2
            if below + box.height / point <= ax.bbox.height / point:
                label.set_position((-1, inward * below))
            else:
                label_start = (box.x0 - 2 * point - ax.bbox.x0) / ax.bbox.width
                line.set_xdata([0, max(label_start, 0.3)])

    def _apply_log_axis(self, ax: Axes, vmax: float, horizontal: bool) -> None:
        """Switch the value axis to ``log(1 + value)`` with ticks in original
        units: 0 and as many powers of ten as fit without overprinting."""
        set_scale = ax.set_xscale if horizontal else ax.set_yscale
        set_scale("function", functions=(np.log1p, np.expm1))

        if vmax < 10:  # fewer than two decades: evenly spaced ticks say more
            candidates = ticker.MaxNLocator(nbins=3).tick_values(0, vmax)
            candidates = [tick for tick in candidates if 0 < tick <= vmax]
        else:
            candidates = [10.0**k for k in range(int(np.log10(vmax)) + 1)]
        fig_width, fig_height = ax.figure.get_size_inches() * 72
        box = ax.get_position()
        axis_pt = box.width * fig_width if horizontal else box.height * fig_height

        def position(tick: float) -> float:
            return axis_pt * np.log1p(tick) / np.log1p(vmax)

        # Keep 0 and the largest tick, then fill in downwards where there is room.
        kept: list[float] = []
        for tick in reversed(candidates):
            label_pt = self.fontsize * (0.7 * len(f"{tick:g}") + 0.5)
            spacing = label_pt if horizontal else 1.2 * self.fontsize
            if position(tick) >= spacing and (
                not kept or position(kept[-1]) - position(tick) >= spacing
            ):
                kept.append(tick)
        ticks = [0.0, *reversed(kept)]
        set_ticks = ax.set_xticks if horizontal else ax.set_yticks
        set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])

    def legend_entries(self) -> dict[str, dict] | None:
        # A legend only makes sense for the stacked (cmap) form; a single series
        # drawn in one ``color`` has nothing to key.
        if not self.show_legend or not self.cmap:
            return None
        present = {c: self.cmap[c] for c in self.frame.columns if c in self.cmap}
        if not present:
            return None
        return {self.label or "value": present}

    def subset(self, feat=None, samp=None) -> "BarTrack":
        new = copy.copy(self)
        if self.side in ("top", "bottom"):
            if samp is not None:
                new.frame = self.frame.iloc[samp]
        elif feat is not None:
            new.frame = self.frame.iloc[feat]
        return new


def _fit_annot_fontsize(ax: Axes, shape: tuple[int, int], requested: float) -> float:
    """Cap heatmap annotation font size so ``0.50`` fits inside narrow strips."""
    nrows, ncols = shape
    if nrows <= 0 or ncols <= 0 or ax.figure is None:
        return float(requested)
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    cell_w_pt = pos.width * fig_w * 72.0 / ncols
    cell_h_pt = pos.height * fig_h * 72.0 / nrows
    # "0.50" in DejaVu Sans spans roughly 2.45 * fontsize points in width.
    max_for_width = (cell_w_pt * 0.86) / 2.45
    max_for_height = cell_h_pt * 0.78
    return max(3.5, min(float(requested), max_for_width, max_for_height))


class FreqTrack(Track):
    """Per-feature frequency annotation column drawn right of the matrix."""

    side = "right"

    def __init__(
        self,
        freq_data: pd.DataFrame,
        *,
        line_color: str = "white",
        annot: bool = True,
        annot_fontsize: int = 8,
        linewidths: float = 1,
        xtick_fontsize: int = 9,
        vmin: float | None = 0.0,
        vmax: float | None = 1.0,
    ) -> None:
        self.freq_data = freq_data
        self.line_color = line_color
        self.annot = annot
        self.annot_fontsize = annot_fontsize
        self.linewidths = linewidths
        self.xtick_fontsize = xtick_fontsize
        self.size = (
            max(1.6, 1.4 * freq_data.shape[1])
            if annot
            else max(1.0, float(freq_data.shape[1]))
        )
        # Frequencies are proportions, so the colour scale is pinned to 0-1 by
        # default; this keeps every freq strip (overall and per-group sections)
        # on one comparable scale. Pass vmin/vmax to override.
        self.vmin = vmin
        self.vmax = vmax

    def render(self, ax: Axes) -> Axes:
        effective_fontsize = _fit_annot_fontsize(
            ax, self.freq_data.shape, self.annot_fontsize
        )
        sns.heatmap(
            self.freq_data,
            cbar=False,
            linewidths=_fit_linewidths(ax, self.linewidths, self.freq_data.shape),
            linecolor=self.line_color,
            ax=ax,
            xticklabels=self.freq_data.columns,
            yticklabels=False,
            annot=self.annot,
            fmt=".2f",
            annot_kws={"size": effective_fontsize},
            cmap="Blues",
            vmin=self.vmin,
            vmax=self.vmax,
        )
        # Vertical column labels: freq columns (e.g. "LUAD_freq") read better
        # rotated, and stay aligned under the narrow per-section strips.
        ax.set_xticklabels(
            self.freq_data.columns, rotation=90, fontsize=self.xtick_fontsize
        )
        ax.set_ylabel("")
        ax.set_yticks([])  # hide y-axis
        return ax

    def subset(self, feat=None, samp=None) -> "FreqTrack":
        new = copy.copy(self)
        if feat is not None:
            new.freq_data = self.freq_data.iloc[feat]
        return new


class CategoricalTrack(Track):
    """Single categorical annotation strip.

    Bound to either axis of the main matrix via ``side`` (S3 — feature and
    sample annotations are the same kind of track):

    - ``side`` in ``("top", "bottom")`` → sample-aligned, horizontal strip;
      ``data`` is 1xN (the metadata field as a row), its name labels the y-axis.
    - ``side`` in ``("left", "right")`` → feature-aligned, vertical strip;
      ``data`` is Nx1 (the metadata field as a column), its name labels the
      x-axis; feature ticks are left to the main heatmap.
    """

    side = "bottom"

    def __init__(
        self,
        data: pd.DataFrame,
        column_cmap: dict,
        name: str,
        *,
        side: str = "bottom",
        line_color: str = "white",
        linewidths: float = 1,
        alpha: float = 1.0,
        annotate: bool = False,
        annotation_font_size: int = 10,
        annotate_text_color: str = "black",
        ytick_fontsize: int = 10,
        size: float = 1.0,
    ) -> None:
        self.data = data  # 1xN (sample-aligned) or Nx1 (feature-aligned)
        self.column_cmap = column_cmap
        self.name = name
        self.side = side
        self.line_color = line_color
        self.linewidths = linewidths
        self.alpha = alpha
        self.annotate = annotate
        self.annotation_font_size = annotation_font_size
        self.annotate_text_color = annotate_text_color
        self.ytick_fontsize = ytick_fontsize
        self.size = size

    def render(self, ax: Axes) -> Axes:
        horizontal = self.side in ("top", "bottom")
        _fig, ax, _info = draw_categorical_heatmap(
            table=self.data,
            category_cmap=self.column_cmap,
            ax=ax,
            linecolor=self.line_color,
            linewidths=self.linewidths,
            xticklabels=False,
            yticklabels=list(self.data.index) if horizontal else False,
            alpha=self.alpha,
            vmin=0,
            vmax=len(self.column_cmap),
        )

        if self.annotate:
            for i in range(self.data.shape[0]):
                for j in range(self.data.shape[1]):
                    ax.text(
                        j + 0.5,
                        i + 0.5,  # center the text
                        f"{self.data.iloc[i, j]}",
                        ha="center",
                        va="center",
                        fontsize=self.annotation_font_size,
                        color=self.annotate_text_color,
                    )

        if horizontal:
            ax.set_xticks([])
            ax.set_yticks([i + 0.5 for i in range(len(self.data.index))])
            ax.set_yticklabels(
                self.data.index, rotation=0, fontsize=self.ytick_fontsize
            )
            ax.set_xlabel("")
            ax.tick_params(axis="x", which="both", bottom=False, top=False)
        else:
            # feature-aligned: name on x, leave feature ticks to the heatmap
            ax.set_yticks([])
            ax.set_xticks([j + 0.5 for j in range(len(self.data.columns))])
            ax.set_xticklabels(
                self.data.columns, rotation=90, fontsize=self.ytick_fontsize
            )
            ax.set_ylabel("")
            ax.tick_params(axis="y", which="both", left=False, right=False)
        return ax

    def legend_entries(self) -> dict[str, dict]:
        return {self.name: self.column_cmap}

    def subset(self, feat=None, samp=None) -> "CategoricalTrack":
        new = copy.copy(self)
        data = self.data
        if self.side in ("top", "bottom"):
            if samp is not None:
                data = data.iloc[:, samp]
        elif feat is not None:
            data = data.iloc[feat]
        new.data = data
        return new


class NumericTrack(Track):
    """Single numeric annotation strip with a configurable colorbar.

    The value scale (a colorbar) can be placed in three ways via ``colorbar``:

    - ``"legend"`` (default): contributed to the shared legend area as a stacked
      colorbar — readable even with several numeric columns (the inset bars get
      cramped when stacked on thin strips, PLOTTING_REVIEW P1#3).
    - ``"inset"``: a small colorbar beside the strip itself.
    - ``"off"``: no colorbar.
    """

    side = "bottom"

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        side: str = "bottom",
        cmap: str = "Blues",
        name: str | None = None,
        line_color: str = "white",
        linewidths: float = 1,
        alpha: float = 1,
        annotate: bool = False,
        annotation_font_size: int = 10,
        fmt: str = ".2f",
        ytick_fontsize: int = 10,
        colorbar: str | bool = "legend",
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        self.data = data  # 1xN (sample-aligned) or Nx1 (feature-aligned)
        self.side = side
        self.cmap = cmap
        # default label: the metadata column name (row for sample, col for feature)
        self.name = name
        self.line_color = line_color
        self.linewidths = linewidths
        self.alpha = alpha
        self.annotate = annotate
        self.annotation_font_size = annotation_font_size
        self.fmt = fmt
        self.ytick_fontsize = ytick_fontsize
        self.colorbar = _normalize_colorbar(colorbar)
        # explicit range overrides data-derived range (shared across sections)
        self.vmin = vmin
        self.vmax = vmax
        self._vmin: float | None = None
        self._vmax: float | None = None

    @property
    def label(self) -> str:
        if self.name is not None:
            return self.name
        horizontal = self.side in ("top", "bottom")
        return str(self.data.index[0] if horizontal else self.data.columns[0])

    def render(self, ax: Axes) -> Axes:
        horizontal = self.side in ("top", "bottom")
        # Color range: explicit if given (shared across grouped sections), else
        # symmetric around 0 for the diverging "coolwarm" map, otherwise data span.
        if self.vmin is not None and self.vmax is not None:
            vmin, vmax = self.vmin, self.vmax
        elif self.cmap == "coolwarm":
            vextreme = max(abs(self.data.min().min()), abs(self.data.max().max()))
            vmin, vmax = -vextreme, vextreme
        else:
            vmin = float(self.data.min().min())
            vmax = float(self.data.max().max())
        self._vmin, self._vmax = vmin, vmax

        sns.heatmap(
            self.data,
            cmap=self.cmap,
            cbar=False,
            linewidths=_fit_linewidths(ax, self.linewidths, self.data.shape),
            linecolor=self.line_color,
            ax=ax,
            xticklabels=False,
            yticklabels=list(self.data.index) if horizontal else False,
            annot=self.annotate,
            fmt=self.fmt if self.annotate else "",
            annot_kws={"size": self.annotation_font_size} if self.annotate else None,
            alpha=self.alpha,
            vmin=vmin,
            vmax=vmax,
        )
        if horizontal:
            ax.set_yticks([i + 0.5 for i in range(len(self.data.index))])
            ax.set_yticklabels(
                self.data.index, rotation=0, fontsize=self.ytick_fontsize
            )
            ax.set_xticks([])
            ax.set_xlabel("")
        else:
            ax.set_yticks([])
            ax.set_xticks([j + 0.5 for j in range(len(self.data.columns))])
            ax.set_xticklabels(
                self.data.columns, rotation=90, fontsize=self.ytick_fontsize
            )
            ax.set_ylabel("")

        if self.colorbar == "inset":
            self._draw_colorbar(ax, vmin, vmax)
        return ax

    def colorbar_legend(self) -> dict | None:
        """Colorbar spec for the shared legend area, or None unless
        ``colorbar="legend"`` and a range is known (explicit, or set by render).
        Explicit range is preferred so grouped rendering — which renders sliced
        copies, not this instance — still contributes the legend."""
        if self.colorbar != "legend":
            return None
        vmin = self.vmin if self.vmin is not None else self._vmin
        vmax = self.vmax if self.vmax is not None else self._vmax
        if vmin is None:
            return None
        return {
            "label": self.label,
            "colormap": self.cmap,
            "vmin": vmin,
            "vmax": vmax,
        }

    def _draw_colorbar(self, ax: Axes, vmin: float, vmax: float) -> None:
        """Draw a compact colorbar in an inset axis just right of the strip."""
        cax = ax.inset_axes([1.01, 0.0, 0.01, 1.0])
        cbar = ax.figure.colorbar(
            cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=self.cmap),
            cax=cax,
            ticks=[vmin, vmax],
        )
        cbar.ax.tick_params(labelsize=7, length=2, width=0.5)
        for spine in cbar.ax.spines.values():
            spine.set_visible(False)

    def subset(self, feat=None, samp=None) -> "NumericTrack":
        new = copy.copy(self)
        data = self.data
        if self.side in ("top", "bottom"):
            if samp is not None:
                data = data.iloc[:, samp]
        elif feat is not None:
            data = data.iloc[feat]
        new.data = data
        return new
