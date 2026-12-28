from __future__ import annotations

import copy
import re
import warnings
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import offset_copy
from .BasePlot import BasePlot
from .style import ACCENT, TEXT_COLOR
from .Track import (
    Track,
    MainMatrixTrack,
    NumericMatrixTrack,
    BarTrack,
    FreqTrack,
    CategoricalTrack,
    NumericTrack,
    draw_categorical_heatmap,
)

# Type checking imports to avoid circular dependencies
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from ..core.PivotTable import PivotTable


def _percent_label(percent: float) -> str:
    """``46.3`` -> ``"46%"``, rounded like the heat strip's two decimals so the
    two styles never disagree on a tie (0.465 is ``0.47`` there, so ``47%``)."""
    return f"{float(f'{percent / 100:.2f}'):.0%}"


class _PlacedTitle(NamedTuple):
    """A group title and its place, in points along the sample or feature axis."""

    text: str
    start: float
    end: float
    shift: float  # from its aligned position, to stay within the limits
    lane: int  # 0 is nearest the matrix
    depth: float  # distance between the lane and the tracks


class OncoPlot(BasePlot):
    """
    OncoPlot class for creating oncoplots (mutation heatmaps) with metadata annotations.

    This class provides comprehensive functionality for visualizing mutation data along with
    sample and feature metadata, including TMB (Tumor Mutation Burden) plots, frequency plots,
    and categorical/numeric metadata annotations.

    Inherits from BasePlot to utilize unified legend management and save functionality.
    """

    # Above this many samples, render() hides the per-column tick labels by
    # default (they overprint into an unreadable smear); override per call with
    # render(show_sample_labels=True/False).
    _SAMPLE_LABEL_LIMIT = 50

    def __init__(self, pivot_table, **kwargs):
        """
        Initialize OncoPlot with a PivotTable and configuration options.

        Parameters
        ----------
        pivot_table : PivotTable
            The PivotTable instance containing mutation data and metadata
        **kwargs : dict
            Configuration options passed to set_config()
        """
        # Initialize BasePlot
        super().__init__()

        # Load PivotTable
        self.pivot_table = pivot_table
        self.feature_metadata = pivot_table.feature_metadata
        self.sample_metadata = pivot_table.sample_metadata

        # Registered tracks (declarative path).
        self.tracks: list[Track] = []

        # Optional axis grouping (drawn by render() as separators + titles).
        self._feature_groups: dict | None = None
        self._sample_groups: dict | None = None
        self._last_auto_group_track: CategoricalTrack | None = None

        self.set_config(**kwargs)

    def set_config(
        self,
        line_color: str = "white",
        cmap: str | dict = "nonsynonymous",
        figsize: tuple = (20, 15),
        width_ratios: list[int] | None = None,
        height_ratios: list[int] | None = None,
        wspace: float = 0.015,
        hspace: float = 0.02,
        categorical_columns: list[str] | None = None,
        numeric_columns: list[str] | None = None,
        ytick_fontsize: int = 10,
    ) -> OncoPlot:
        """
        Configure OncoPlot appearance and layout settings.

        Parameters
        ----------
        line_color : str, default "white"
            Color of lines between heatmap cells
        cmap : str or dict, default "nonsynonymous"
            Color map for mutation types
        figsize : tuple, default (20, 15)
            Figure size (width, height)
        width_ratios : list, default [25, 1, 1, 2]
            Layout hint; only the main-matrix width (``width_ratios[0]``) is used
            by ``render()`` to size the heatmap column relative to side tracks.
        height_ratios : list, default [1, 20]
            Layout hint; only the main-matrix height (``height_ratios[-1]``) is
            used by ``render()``.
        wspace : float, default 0.015
            Default inter-axis width spacing for ``render()``.
        hspace : float, default 0.02
            Default inter-axis height spacing for ``render()``.
        categorical_columns : list, default []
            Categorical metadata columns drawn by ``plot_categorical_metadata()``.
        numeric_columns : list, default []
            Numeric metadata columns drawn by ``plot_numeric_metadata()``.
        ytick_fontsize : int, default 10
            Font size for y-axis tick labels

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """

        self.line_color = line_color
        self.cmap = self.color_manager.get_cmap(cmap) if isinstance(cmap, str) else cmap
        self.figsize = figsize
        self.width_ratios = (
            [25, 1, 1, 2] if width_ratios is None else list(width_ratios)
        )
        self.height_ratios = [1, 20] if height_ratios is None else list(height_ratios)
        self.wspace = wspace
        self.hspace = hspace
        self.categorical_columns = (
            [] if categorical_columns is None else list(categorical_columns)
        )
        self.numeric_columns = [] if numeric_columns is None else list(numeric_columns)
        self.ytick_fontsize = ytick_fontsize
        return self

    def plot_numeric_metadata(
        self,
        annotate: bool = False,
        annotation_font_size: int = 10,
        fmt: str = ".2f",
        cmap: str = "Blues",
        cmap_dict: dict | None = None,
        alpha: float = 1,
        linewidths: float = 1,
        colorbar: str | bool = "legend",
    ) -> OncoPlot:
        """
        Register one numeric sample-annotation track per ``numeric_columns``.

        Backward-compatible convenience over :meth:`add_sample_annotation`:
        registers the tracks (drawn on the next :meth:`render`). The columns come
        from ``numeric_columns`` configured in :meth:`set_config`.

        Parameters
        ----------
        annotate : bool, default False
            Whether to display numeric values on the heatmap
        annotation_font_size : int, default 10
            Font size for annotations
        fmt : str, default ".2f"
            Format string for numeric annotations
        cmap : str, default "Blues"
            Default colormap for numeric data
        cmap_dict : dict, optional
            Dictionary mapping column names to specific colormaps
        alpha : float, default 1
            Transparency level (0-1)
        linewidths : float, default 1
            Width of lines between cells
        colorbar : {"legend", "inset", "off"}, default "legend"
            Where to draw each column's colorbar: ``"legend"`` stacks them in the
            shared legend area (best with several numeric columns), ``"inset"``
            puts a small one beside each strip, ``"off"`` none. Accepts a bool
            (True→inset, False→off). (PLOTTING_REVIEW P1#3.)
        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        for col in self.numeric_columns:
            col_cmap = cmap_dict.get(col, "Blues") if cmap_dict else "Blues"
            self.tracks.append(
                NumericTrack(
                    self.sample_metadata[[col]].T,
                    side="bottom",
                    cmap=col_cmap,
                    name=col,
                    line_color=self.line_color,
                    linewidths=linewidths,
                    alpha=alpha,
                    annotate=annotate,
                    annotation_font_size=annotation_font_size,
                    fmt=fmt,
                    ytick_fontsize=self.ytick_fontsize,
                    colorbar=colorbar,
                )
            )
        return self

    @staticmethod
    def categorical_heatmap(
        table,
        category_cmap,
        ax=None,
        fig_size=(10, 6),
        unknown_color="white",
        linecolor="white",
        **kwargs,
    ):
        """Backward-compatible delegate to :func:`Track.draw_categorical_heatmap`."""
        return draw_categorical_heatmap(
            table,
            category_cmap,
            ax=ax,
            fig_size=fig_size,
            unknown_color=unknown_color,
            linecolor=linecolor,
            **kwargs,
        )

    def mutation_heatmap(
        self,
        cmap_dict: dict | None = None,
        linecolor: str = "white",
        linewidths: float = 1,
        show_frame: bool = False,
        n: int = 3,
        yticklabels: bool = True,
        ytick_fontsize: int | None = None,
        show_ylabel: bool = False,
        show_all_categories: bool = False,
    ) -> OncoPlot:
        """
        Plot the main mutation heatmap using categorical color coding.

        Legacy shorthand for the canonical ``main(kind="mutation")``; prefer
        ``main()`` in new code.

        Parameters
        ----------
        cmap_dict : dict, optional
            Color mapping for mutation types
        linecolor : str, default "white"
            Color of lines between cells
        linewidths : int, default 1
            Width of lines between cells
        show_frame : bool, default False
            Whether to show frames around groups of columns
        n : int, default 3
            Number of columns per frame group
        yticklabels : bool, default True
            Whether to show y-tick labels (feature names)
        ytick_fontsize : int, optional
            Font size for y-axis tick labels (defaults to self.ytick_fontsize)
        show_ylabel : bool, default False
            Whether to show y-axis label
        show_all_categories : bool, default False
            If False (default), the legend lists only mutation categories that
            occur in the data and are not wild-type; set True to force the full
            colormap (PLOTTING_REVIEW P1#4).
        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        if cmap_dict is None:
            cmap_dict = self.cmap
        if ytick_fontsize is None:
            ytick_fontsize = self.ytick_fontsize

        # Register-only convenience over main(kind="mutation"); drawn on render().
        self.tracks.append(
            MainMatrixTrack(
                self.pivot_table,
                cmap_dict,
                linecolor=linecolor,
                linewidths=linewidths,
                show_frame=show_frame,
                n=n,
                yticklabels=yticklabels,
                ytick_fontsize=ytick_fontsize,
                show_ylabel=show_ylabel,
                show_all_categories=show_all_categories,
            )
        )
        return self

    def main(
        self, kind: str = "mutation", cmap_dict: dict | None = None, **kwargs
    ) -> OncoPlot:
        """Register the main matrix track for the declarative ``render()`` path.

        Parameters
        ----------
        kind : {"mutation", "cnv"}, default "mutation"
            ``"mutation"`` registers a categorical :class:`MainMatrixTrack`;
            ``"cnv"`` (alias ``"numeric"``) registers a continuous
            :class:`NumericMatrixTrack` for log2-ratio data.
        cmap_dict : dict, optional
            Categorical colormap (mutation only); defaults to ``self.cmap``.
        **kwargs
            Forwarded to the matrix track (e.g. ``show_frame``, ``yticklabels``
            for mutation; ``cmap``, ``symmetric`` for cnv).

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining.
        """
        kwargs.setdefault("ytick_fontsize", self.ytick_fontsize)
        if kind == "mutation":
            if cmap_dict is None:
                cmap_dict = self.cmap
            self.tracks.append(MainMatrixTrack(self.pivot_table, cmap_dict, **kwargs))
        elif kind in ("cnv", "numeric"):
            self.tracks.append(NumericMatrixTrack(self.pivot_table, **kwargs))
        else:
            raise ValueError(f"Unknown kind {kind!r}; expected 'mutation' or 'cnv'.")
        return self

    def add_track(self, track: Track) -> OncoPlot:
        """Register an arbitrary pre-built :class:`Track` for ``render()``.

        The escape hatch behind the curated ``add_*`` helpers: any ``Track``
        subclass (e.g. a :class:`BarTrack` placed on any side) can be attached
        here. Position and order follow ``(side, registration order)`` — the
        track's ``side`` places it on top/bottom/left/right, and the order in
        which tracks are added sets distance from the matrix (first added =
        outermost). No separate ordering parameter is needed.

        Examples
        --------
        >>> tmb_cols = [f"tmb_{g}" for g in ColorManager.FUNCTIONAL_ORDER]
        >>> functional_counts = pt.sample_metadata[tmb_cols].rename(
        ...     columns=lambda col: col.removeprefix("tmb_")
        ... )
        >>> op.add_track(BarTrack(
        ...     functional_counts, side="top", label="Mutation count",
        ...     cmap=ColorManager.FUNCTIONAL_CMAP))
        """
        self.tracks.append(track)
        return self

    def _has_categorical_classes(self) -> bool:
        """Return True if the main matrix holds categorical mutation class labels."""
        if any(isinstance(t, NumericMatrixTrack) for t in self.tracks):
            return False
        values = pd.DataFrame(self.pivot_table)
        if values.empty:
            return False
        if all(
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            for dtype in values.dtypes
        ):
            return False
        if all(pd.api.types.is_bool_dtype(dtype) for dtype in values.dtypes):
            return False
        return any(
            isinstance(label, str) and label not in MainMatrixTrack._WILDTYPE
            for label in pd.unique(values.to_numpy().ravel())
        )

    def _observed_matrix(self, sample_ids=None) -> pd.DataFrame:
        """Matrix values (optionally subset to ``sample_ids``) with unobserved
        cells cleared so class breakdowns match ObservationMask denominators."""
        values = pd.DataFrame(self.pivot_table)
        if sample_ids is not None:
            values = values.loc[:, sample_ids]
        obs_mask = getattr(self.pivot_table, "observation_mask", None)
        if obs_mask is not None:
            observed = (
                obs_mask.to_frame()
                .reindex(index=values.index, columns=values.columns, fill_value=False)
                .astype(bool)
            )
            values = values.where(observed, False)
        return values

    def _ordered_class_cmap(self) -> tuple[list[str], dict]:
        """Return ``(classes_present, extended_cmap)`` aligned to the main matrix."""
        class_cmap = MainMatrixTrack._colour_every_class(self.pivot_table, self.cmap)
        present = set(pd.unique(pd.DataFrame(self.pivot_table).to_numpy().ravel()))
        ordered = [
            cls
            for cls in class_cmap
            if cls in present and cls not in MainMatrixTrack._WILDTYPE
        ]
        return ordered, class_cmap

    def _functional_group_counts(self, *, required: bool) -> pd.DataFrame | None:
        """Build per-sample functional-group counts from ``tmb_*`` metadata columns.

        Without those columns: raise if ``required``, else return None.
        """
        order = list(self.color_manager.FUNCTIONAL_ORDER)
        tmb_cols = [f"tmb_{group}" for group in order]
        missing = [c for c in tmb_cols if c not in self.sample_metadata.columns]
        if missing:
            if not required:
                return None
            raise ValueError(
                f"color_by='functional_group' requires sample_metadata columns "
                f"{tmb_cols}; missing {missing}. Convert from a MAF (which attaches "
                "them automatically) or pass color_by='class' or color_by='none'."
            )
        return (
            self.sample_metadata[tmb_cols]
            .rename(columns=lambda col: col.removeprefix("tmb_"))
            .apply(pd.to_numeric, errors="coerce")
        )

    def _sums_to_column(self, counts: pd.DataFrame, bar_col: str) -> bool:
        """Whether stacking ``counts`` gives exactly the bars of ``bar_col``.

        False without a single mutation: any all-zero column would match then.
        """
        column = self.sample_metadata[bar_col]
        if bar_col != "mutations_count" and (
            not pd.api.types.is_numeric_dtype(column)
            or pd.api.types.is_bool_dtype(column)
        ):
            return False
        totals = counts.sum(axis=1, min_count=1).to_numpy(dtype=float)
        expected = pd.to_numeric(column, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        return bool((totals > 0).any()) and np.allclose(
            totals, expected, equal_nan=True
        )

    def _bar_stack(self, bar_col: str, color_by: str) -> tuple | None:
        """``(counts, cmap)`` to stack the bars of ``bar_col``, or None for a
        single series. An explicit ``color_by`` that cannot be drawn raises."""
        explicit = color_by != "auto"
        if color_by in ("auto", "functional_group"):
            counts = self._functional_group_counts(required=explicit)
            if counts is not None and (
                self._sums_to_column(counts, bar_col)
                or (explicit and bar_col == "mutations_count")
            ):
                nonzero = [c for c in counts if (counts[c].fillna(0) > 0).any()]
                return counts[nonzero or counts.columns], (
                    self.color_manager.FUNCTIONAL_CMAP
                )
        if color_by == "class" or (
            color_by == "auto" and self._has_categorical_classes()
        ):
            counts, class_cmap = self._sample_class_counts()
            if explicit and counts.empty:
                raise ValueError(
                    "color_by='class' requires categorical mutation classes in the "
                    "main matrix (not a purely numeric or boolean table)."
                )
            if not counts.empty and (
                self._sums_to_column(counts, bar_col)
                or (explicit and bar_col == "mutations_count")
            ):
                return counts, class_cmap
        if explicit:
            raise ValueError(
                f"color_by={color_by!r} cannot stack {bar_col!r}: the mutation "
                "counts per sample do not add up to that column, so the bars would "
                "show other values than their label says. Use "
                "bar_col='mutations_count' (with label= for another title), or "
                "color_by='auto' / 'none' for single-colour bars."
            )
        return None

    def _sample_class_counts(self) -> tuple[pd.DataFrame, dict]:
        """Count per-sample occurrences of each non-wildtype class in the matrix."""
        ordered, class_cmap = self._ordered_class_cmap()
        if not ordered:
            return pd.DataFrame(index=self.sample_metadata.index), class_cmap
        values = self._observed_matrix()
        counts = pd.DataFrame(
            {cls: (values == cls).sum(axis=0).astype(float) for cls in ordered},
            index=values.columns,
        ).reindex(self.sample_metadata.index, fill_value=0.0)
        return counts, class_cmap

    def _infer_freq_sample_subset(self, column: str):
        """Infer the sample subset corresponding to ``column`` (e.g. ``LUAD_freq``)."""
        if column == "freq" or not column.endswith("_freq"):
            return self.pivot_table.columns
        group_name = column.removesuffix("_freq")
        if self._sample_groups:
            by = self._sample_groups["by"]
            if by in self.sample_metadata.columns:
                vals = self.sample_metadata[by].astype(str)
                if (vals == group_name).any():
                    return self.sample_metadata.index[vals == group_name]
        for col in self.sample_metadata.columns:
            series = self.sample_metadata[col]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
                series
            ):
                continue
            matches = series.notna() & (series.astype(str) == group_name)
            if matches.any():
                return self.sample_metadata.index[matches]
        return self.pivot_table.columns

    def add_bar(
        self,
        bar_col: str = "mutations_count",
        side: str = "top",
        *,
        color_by: Literal["auto", "class", "functional_group", "none"] = "auto",
        label: str | None = None,
        **kwargs,
    ) -> OncoPlot:
        """Register a per-sample bar track for ``render()``.

        Parameters
        ----------
        bar_col : str, default "mutations_count"
            Column in ``sample_metadata`` to plot.
        side : {"top", "bottom"}, default "top"
            Side of the matrix to place the bar track on.
        color_by : {"auto", "class", "functional_group", "none"}, default "auto"
            How to stack the bars when ``color`` is not given explicitly and
            ``scale="linear"``:

            - ``"auto"`` (default): stack by ``tmb_<group>`` functional groups
              when present and summing to ``bar_col`` (coloured with
              :attr:`ColorManager.FUNCTIONAL_CMAP`), else by per-sample matrix
              classes when they sum to ``bar_col``, else single-series
              monochrome. The values decide, so a renamed copy of
              ``mutations_count`` is stacked too. On ``scale="log"`` falls back
              to monochrome.
            - ``"functional_group"``: stack by ``tmb_<group>`` columns.
            - ``"class"``: stack by per-sample mutation classes in the matrix
              (coloured to match the main matrix without duplicating its legend).
            - ``"none"``: always draw a single-series monochrome bar.

            ``"functional_group"`` and ``"class"`` raise for a ``bar_col`` other
            than ``mutations_count`` whose values the counts do not add up to.
        label : str, optional
            Title drawn for the track, by default ``bar_col``.
            :meth:`summary` keeps reporting ``bar_col``.
        **kwargs
            Forwarded to :class:`BarTrack`. Pass the same ``unit=`` to bars that
            should be compared, so they are drawn on one scale. ``scale="log"``
            keeps small bars readable when a few samples are far above the rest;
            zeros stay on the labelled 0 baseline and the label ends in ``(log)``.
            ``show_median=True`` adds a dashed line labelled ``Median: 10``, one
            per sample group after :meth:`group_samples`; ``median_format`` sets
            how the number is written.
        """
        valid_color_by = ("auto", "class", "functional_group", "none")
        if color_by not in valid_color_by:
            raise ValueError(
                f"color_by must be one of {valid_color_by}; got {color_by!r}"
            )
        if bar_col not in self.sample_metadata.columns:
            hint = (
                " Attach audited TMB from MAF.calculate_tmb_audit().summary first."
                if bar_col == "TMB"
                else ""
            )
            raise ValueError(f"Column '{bar_col}' not found in sample metadata.{hint}")

        scale = kwargs.get("scale", "linear")
        explicit_color = "color" in kwargs
        data = self.sample_metadata[bar_col].values
        track_kwargs = dict(kwargs)
        shares_main_cmap = False

        if not explicit_color and color_by != "none":
            stack = None
            if scale != "log":
                stack = self._bar_stack(bar_col, color_by)
            elif color_by != "auto":
                raise ValueError(
                    f"color_by={color_by!r} cannot be combined with scale='log' "
                    "because stacked bars cannot be drawn on a log axis. "
                    "Use scale='linear', or pass color_by='auto' / 'none'."
                )
            if stack is not None:
                data, stack_cmap = stack
                bar_cmap = track_kwargs.setdefault("cmap", stack_cmap)
                shares_main_cmap = (
                    stack_cmap is not self.color_manager.FUNCTIONAL_CMAP
                    or all(self.cmap.get(c) == bar_cmap.get(c) for c in data.columns)
                )
                if shares_main_cmap and any(
                    isinstance(t, MainMatrixTrack) for t in self.tracks
                ):
                    track_kwargs.setdefault("show_legend", False)

        track = BarTrack(data, label or bar_col, side=side, **track_kwargs)
        track._shares_main_cmap = shares_main_cmap
        track.summary_info = self._column_info(
            self.sample_metadata[bar_col], bar_col, "sample_metadata"
        )
        self._warn_uninformative(track.summary_info)
        self.tracks.append(track)
        return self

    @staticmethod
    def _column_info(series: pd.Series, column: str, source: str) -> dict:
        """Facts about the data behind one track, for :meth:`summary`."""
        n_values = int(len(series))
        n_missing = int(series.isna().sum())
        return {
            "column": str(column),
            "source": source,
            "n_values": n_values,
            "n_missing": n_missing,
            "n_distinct": int(series.nunique(dropna=True)),
        }

    @staticmethod
    def _warn_uninformative(info: dict) -> None:
        """Warn at registration when a track's column cannot show anything."""
        if info["n_values"] and info["n_missing"] == info["n_values"]:
            warnings.warn(
                f"Column {info['column']!r} in {info['source']} is entirely "
                "missing (NaN) for the plotted items, so its track will be blank. "
                "Check the metadata mapping (IDs, value spelling) before plotting.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _require_columns(metadata, columns, where: str, hint: str = "") -> None:
        """Raise a ValueError naming missing columns and what is available."""
        missing = [c for c in columns if c not in metadata.columns]
        if missing:
            available = list(metadata.columns)
            raise ValueError(
                f"Column(s) {missing} not found in {where}. "
                f"Available: {available[:15]}{'...' if len(available) > 15 else ''}."
                f"{hint}"
            )

    _FREQ_HINT = (
        " Frequencies are computed on the table, not the plot: call "
        "`table = table.add_freq()` (or `add_freq(groups=...)` for per-group "
        "columns) before `table.plot.oncoplot()`."
    )

    def add_freq(
        self,
        freq_columns: list[str] | None = None,
        side: str = "right",
        *,
        style: str = "heatmap",
        color_by_class: bool | None = None,
        **kwargs,
    ) -> OncoPlot:
        """Register a per-feature frequency track for ``render()``.

        Parameters
        ----------
        freq_columns : list of str, default ["freq"]
            ``feature_metadata`` columns to draw, one strip each (e.g.
            ``["LUAD_freq", "LUSC_freq"]``). Populate group-specific columns with
            :meth:`PivotTable.add_freq` (``groups=`` or ``group_col=``).
        side : {"right", "left"}, default "right"
            Which side of the matrix to place the strip(s) on.
        style : {"heatmap", "bar"}, default "heatmap"
            ``"heatmap"`` draws colour strips labelled ``0.46``; ``"bar"`` draws
            one bar track per column labelled ``46%``. Both read the same
            ``feature_metadata`` columns.
        color_by_class : bool or None, default None
            For ``style="bar"``: stack each bar by mutation class coloured to
            match the main matrix. ``None`` (default) enables stacking when
            ``color`` is not given explicitly and the matrix holds categorical
            mutation classes; pass ``False`` (or an explicit ``color=``) for
            monochrome bars.
        **kwargs
            Forwarded to :class:`Track.FreqTrack` (e.g. ``annot``, ``linewidths``,
            ``vmin``/``vmax`` — defaults pin the scale to 0–1), or to
            :class:`Track.BarTrack` for ``style="bar"`` (e.g. ``color``,
            ``size``, ``fontsize``). Bars are in percent with ``unit="%"``, so
            all of them share one scale; ``vmax=100`` ends it at 100%.

        Notes
        -----
        For a *signed* per-feature numeric column (e.g. ``delta_freq``) use
        :meth:`add_feature_annotation` with a diverging cmap instead; ``add_freq``
        is for 0–1 proportions on a shared scale.
        """
        freq_columns = ["freq"] if freq_columns is None else list(freq_columns)
        self._require_columns(
            self.feature_metadata, freq_columns, "feature_metadata", self._FREQ_HINT
        )
        if style == "bar":
            return self._add_freq_bars(
                freq_columns, side, kwargs, color_by_class=color_by_class
            )
        if style != "heatmap":
            raise ValueError(f"style must be 'heatmap' or 'bar'; got {style!r}")
        track = FreqTrack(
            self.feature_metadata[freq_columns], line_color=self.line_color, **kwargs
        )
        track.side = side
        track.summary_info = {"columns": [str(c) for c in freq_columns]}
        self.tracks.append(track)
        return self

    # Axis end / longest frequency bar: leaves room for that bar's label.
    _FREQ_BAR_HEADROOM = 1.7

    def _stacked_freq_frame(
        self,
        column: str,
        target_percent: pd.Series,
        ordered_classes: list[str],
        class_cmap: dict,
        sample_ids=None,
    ) -> pd.DataFrame:
        """Build per-gene stacked percentages summing to ``target_percent``.

        ``sample_ids`` are the samples behind ``column``; by default they are
        inferred from its name.
        """
        if sample_ids is None:
            sample_ids = self._infer_freq_sample_subset(column)
        sub = self._observed_matrix(sample_ids)
        counts = pd.DataFrame(
            {cls: (sub == cls).sum(axis=1).astype(float) for cls in ordered_classes},
            index=sub.index,
        )
        target = target_percent.reindex(sub.index).astype(float)
        row_totals = counts.sum(axis=1)
        positive_totals = row_totals > 0
        denom = np.where(positive_totals, row_totals.to_numpy(dtype=float), 1.0)
        scale = np.where(
            positive_totals,
            target.to_numpy(dtype=float) / denom,
            0.0,
        )
        stacked = counts.mul(scale, axis=0)
        # Preserve bar length when metadata has a non-zero frequency for a row
        # whose matrix cells are all wild-type (e.g. manually edited freq).
        missing_breakdown = (target > 0) & (~positive_totals)
        if missing_breakdown.any():
            fallback_col = "Unknown" if "Unknown" in class_cmap else ordered_classes[0]
            if fallback_col not in stacked.columns:
                stacked[fallback_col] = 0.0
            stacked.loc[missing_breakdown, fallback_col] = target[missing_breakdown]
        nan_rows = target.isna()
        if nan_rows.any():
            stacked.loc[nan_rows, :] = np.nan
        return stacked

    def _add_freq_bars(
        self,
        freq_columns: list[str],
        side: str,
        kwargs: dict,
        *,
        color_by_class: bool | None = None,
    ) -> OncoPlot:
        """Register one percent :class:`BarTrack` per frequency column."""
        for track in self._freq_bar_tracks(
            freq_columns, side, kwargs, color_by_class=color_by_class
        ):
            # Read by _group_freq_tracks(), so that the bars of the sample
            # groups look the same.
            track._freq_bar_options = {
                "kwargs": kwargs,
                "color_by_class": color_by_class,
            }
            self._warn_uninformative(track.summary_info)
            self.tracks.append(track)
        return self

    def _freq_bar_tracks(
        self,
        freq_columns: list[str],
        side: str,
        kwargs: dict,
        *,
        color_by_class: bool | None = None,
        sample_ids: dict | None = None,
    ) -> list[BarTrack]:
        """Build one percent :class:`BarTrack` per frequency column.

        ``sample_ids`` maps a column to the samples it was computed on.
        """
        if "color" in kwargs or color_by_class is False:
            use_class_stack = False
        elif color_by_class is True:
            if not self._has_categorical_classes():
                raise ValueError(
                    "color_by_class=True requires categorical mutation classes in the "
                    "main matrix (not a purely numeric or boolean table)."
                )
            use_class_stack = True
        else:
            use_class_stack = self._has_categorical_classes()

        percent = self.feature_metadata[freq_columns] * 100
        fontsize = kwargs.get("fontsize", 8)
        options: dict = {
            "bar_value": True,
            "value_format": _percent_label,
            "fontsize": fontsize,
            "size": self._freq_bar_size(freq_columns, fontsize),
            "unit": "%",
        }
        if use_class_stack:
            ordered_classes, class_cmap = self._ordered_class_cmap()
            options["cmap"] = class_cmap
            options["show_legend"] = False
        else:
            options["color"] = ACCENT
        largest = percent.max().max()
        if largest > 0:
            options["vmax"] = largest * self._FREQ_BAR_HEADROOM
        tracks = []
        for column in freq_columns:
            data = (
                self._stacked_freq_frame(
                    column,
                    percent[column],
                    ordered_classes,
                    class_cmap,
                    (sample_ids or {}).get(column),
                )
                if use_class_stack
                else percent[column]
            )
            track = BarTrack(data, column, side=side, **(options | kwargs))
            track.summary_info = self._column_info(
                percent[column], column, "feature_metadata"
            )
            tracks.append(track)
        return tracks

    def _freq_bar_size(self, freq_columns: list[str], fontsize: float) -> float:
        """Width ratio that fits a bar with its label, and the column title, on
        a figure this wide (a fixed ratio collides on small figures)."""
        title_pt = max(self._text_width_pt(column, 8) for column in freq_columns)
        column_pt = max(7.5 * fontsize, title_pt + 8)
        figure_pt = 72 * 0.775 * self.figsize[0]  # inside matplotlib's margins
        # Matrix plus about 7 units of gene names, spacer and legend.
        other_width = self.width_ratios[0] + 7
        free_pt = max(figure_pt - column_pt * len(freq_columns), figure_pt / 4)
        return max(2.5, other_width * column_pt / free_pt)

    def _add_annotation(self, metadata, columns, side, cmap_dict, default_cmap, kwargs):
        """Register one track per column, dtype-inferred (numeric vs categorical),
        aligned to whichever axis ``metadata`` belongs to. ``transpose`` is keyed
        off ``side``: sample annotations (top/bottom) are 1xN rows, feature
        annotations (left/right) are Nx1 columns.

        ``cmap_dict`` is a per-column override for BOTH dtypes:

        - numeric column -> the entry is the matplotlib cmap name for that
          :class:`Track.NumericTrack`, taking precedence over a global ``cmap``
          passed in ``kwargs``. A ``"coolwarm"`` (diverging) cmap additionally
          triggers a symmetric-around-0 value scale (``[-|max|, +|max|]``), so a
          signed column like ``delta_freq`` centres its midpoint at 0.
        - categorical column -> the entry is a ``{category: color}`` mapping;
          categories without a colour fall back to a ``default_cmap`` palette.

        Columns absent from ``cmap_dict`` use the global ``cmap`` in ``kwargs``
        (numeric, default ``"Blues"`` in NumericTrack) or an auto-generated
        ``default_cmap`` palette (categorical)."""
        columns = [columns] if isinstance(columns, str) else list(columns)
        horizontal = side in ("top", "bottom")
        where = "sample_metadata" if horizontal else "feature_metadata"
        self._require_columns(
            metadata,
            columns,
            where,
            " Attach it with table.add_sample_metadata(df) / "
            "table.add_feature_metadata(df) before plotting.",
        )
        for col in columns:
            series = metadata[col]
            data = series.to_frame().T if horizontal else series.to_frame()
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
                series
            ):
                # per-column cmap from cmap_dict (e.g. "coolwarm" for a signed
                # delta column) takes precedence over a global cmap in kwargs.
                numeric_kwargs = dict(kwargs)
                column_cmap = (cmap_dict or {}).get(col)
                if column_cmap:
                    numeric_kwargs["cmap"] = column_cmap
                track = NumericTrack(
                    data,
                    side=side,
                    name=col,
                    line_color=self.line_color,
                    ytick_fontsize=self.ytick_fontsize,
                    **numeric_kwargs,
                )
            else:
                column_cmap = (cmap_dict or {}).get(col)
                if not column_cmap:
                    column_cmap = self.color_manager.generate_categorical_cmap(
                        series, default_palette=default_cmap
                    )
                track = CategoricalTrack(
                    data,
                    column_cmap,
                    col,
                    side=side,
                    line_color=self.line_color,
                    ytick_fontsize=self.ytick_fontsize,
                    **kwargs,
                )
            track.summary_info = self._column_info(series, col, where)
            self._warn_uninformative(track.summary_info)
            self.tracks.append(track)
        return self

    def add_sample_annotation(
        self,
        columns: str | list[str],
        side: str = "bottom",
        *,
        cmap_dict: dict | None = None,
        default_cmap: str = "pastel",
        **kwargs,
    ) -> OncoPlot:
        """Register sample-aligned annotation tracks (one per column) for
        ``render()``. Numeric columns become NumericTrack (with colorbar),
        others CategoricalTrack.

        Parameters
        ----------
        columns : str or list of str
            ``sample_metadata`` column(s) to draw, one track each.
        side : {"bottom", "top"}, default "bottom"
            Which side of the matrix to place the strips on.
        cmap_dict : dict, optional
            Per-column colour override (numeric cmap name or categorical
            ``{category: color}`` mapping); see :meth:`_add_annotation`.
        default_cmap : str, default "pastel"
            Palette for categorical categories without an explicit colour.
        **kwargs
            Forwarded to the per-column track (``NumericTrack`` /
            ``CategoricalTrack``), e.g. ``annotate``, ``linewidths``, ``size``.

        See Also
        --------
        add_feature_annotation : same, on the feature (row) axis.
        """
        return self._add_annotation(
            self.sample_metadata, columns, side, cmap_dict, default_cmap, kwargs
        )

    def add_feature_annotation(
        self,
        columns: str | list[str],
        side: str = "right",
        *,
        cmap_dict: dict | None = None,
        default_cmap: str = "pastel",
        **kwargs,
    ) -> OncoPlot:
        """Register feature-aligned annotation tracks (one per column) for
        ``render()`` — e.g. ``pathway`` / ``is_driver`` from feature_metadata
        drawn as row-side strips. This is the feature-dimension gap (S3 / P1#2)
        that the eager layout never had a slot for.

        Parameters
        ----------
        columns : str or list of str
            ``feature_metadata`` column(s) to draw, one track each.
        side : {"right", "left"}, default "right"
            Which side of the matrix to place the strips on.
        cmap_dict : dict, optional
            Per-column colour override. For a numeric column the entry is a cmap
            name and takes precedence over a global ``cmap`` in ``kwargs``; a
            ``"coolwarm"`` cmap centres a signed column (e.g. ``delta_freq``)
            symmetrically around 0. For a categorical column it is a
            ``{category: color}`` mapping. See :meth:`_add_annotation`.
        default_cmap : str, default "pastel"
            Palette for categorical categories without an explicit colour.
        **kwargs
            Forwarded to the per-column track (``NumericTrack`` /
            ``CategoricalTrack``), e.g. ``annotate``, ``linewidths``.

        Notes
        -----
        Use this (not :meth:`add_freq`) for signed/continuous feature columns:
        ``add_freq`` is for 0–1 frequency proportions on a shared 0–1 scale,
        while ``add_feature_annotation`` infers the scale per column (and goes
        symmetric for ``coolwarm``).

        Examples
        --------
        >>> # diverging delta_freq strip, symmetric around 0
        >>> op.add_feature_annotation(
        ...     ["delta_freq"], side="right",
        ...     cmap_dict={"delta_freq": "coolwarm"}, annotate=True,
        ... )
        """
        return self._add_annotation(
            self.feature_metadata, columns, side, cmap_dict, default_cmap, kwargs
        )

    def group_features(
        self,
        by: str,
        *,
        gap: float = 0.5,
        show_titles: bool = True,
        title_fontsize: int = 11,
        title_align: str = "start",
    ) -> OncoPlot:
        """Split rows (features) into groups from a ``feature_metadata`` column.

        ``render()`` draws each group as its own section with a whitespace
        ``gap`` (in matrix-cell units) between them and, if ``show_titles``, a
        rotated group label on the left (``title_align`` = ``"start"`` top /
        ``"center"`` / ``"end"`` bottom). Features must already be contiguous by
        group — sort first, e.g. ``table.sort_features(by="pathway")``.
        """
        self._feature_groups = {
            "by": by,
            "gap": gap,
            "show_titles": show_titles,
            "title_fontsize": title_fontsize,
            "title_align": title_align,
        }
        return self

    def group_samples(
        self,
        by: str,
        *,
        gap: float = 0.5,
        show_titles: bool = True,
        title_fontsize: int = 11,
        title_align: str = "start",
        show_n: bool = False,
        freq: bool = False,
        freq_style: Literal["auto", "heatmap", "bar"] = "auto",
        freq_suffix: str = "_freq",
        freq_size: float | None = None,
        freq_annot: bool = True,
        show_group_bar: bool = True,
        group_bar_side: Literal["top", "bottom"] = "top",
        group_bar_cmap: dict | None = None,
    ) -> OncoPlot:
        """Split columns (samples) into groups from a ``sample_metadata`` column.

        ``render()`` draws each group as its own section with a whitespace
        ``gap`` (in matrix-cell units) between them and, if ``show_titles``, a
        group label on top (``title_align`` = ``"start"`` left / ``"center"`` /
        ``"end"`` right). Samples must already be contiguous by group — sort
        first, e.g. ``table.sort_samples_by_group(group_col="subtype", ...)``.

        Per-section frequency
        ---------------------
        With ``freq=True`` each section gets its own frequency strip immediately
        to its right, reading ``feature_metadata[f"{label}{freq_suffix}"]`` (e.g.
        the ``LUAD_freq`` / ``LUSC_freq`` columns produced by
        ``PivotTable.add_freq(groups=...)``). The strips share a 0–1 colour scale
        so groups are comparable; as bars (``freq_style``) they share one
        percent axis, also with ``.add_freq(style="bar")``. An overall frequency bar is independent — add it
        the usual way with ``.add_freq(freq_columns=["freq"])``.

        Parameters
        ----------
        show_n : bool, default False
            Add the number of samples drawn in each section to its title, e.g.
            ``LUAD (n=424)``. If a section is too narrow for that, every title
            has the count on a second line.
        freq : bool, default False
            Draw a per-section frequency strip right of each sample section.
        freq_style : {"auto", "heatmap", "bar"}, default "auto"
            ``"heatmap"`` draws blue strips labelled ``0.46``; ``"bar"`` draws
            bars stacked by mutation class and labelled ``46%``, like
            ``add_freq(style="bar")``, whose options they take over if it is
            used. ``"auto"`` draws bars if the plot has such a track, whether
            it was added before or after this call, and strips otherwise.
        freq_suffix : str, default "_freq"
            Suffix appended to each section label to find its frequency column.
        freq_size : float, optional
            Width of each per-section frequency strip (matrix-cell units). By
            default 1.0 for heatmap strips, and for bars the width of the
            ``add_freq(style="bar")`` tracks, so equal lengths mean equal values.
        freq_annot : bool, default True
            Annotate each strip cell or bar with its frequency value.
        show_group_bar : bool, default True
            Automatically add a thin coloured :class:`CategoricalTrack` for
            ``by`` adjacent to the main matrix unless one with ``name == by`` is
            already registered (so an explicit ``.add_sample_annotation([by])``
            never duplicates the strip).
        group_bar_side : {"top", "bottom"}, default "top"
            Side of the main matrix for the automatic group colour strip.
        group_bar_cmap : dict, optional
            Optional ``{group: color}`` mapping for the automatic group colour
            strip; defaults to a :class:`ColorManager` categorical palette.
        """
        if group_bar_side not in ("top", "bottom"):
            raise ValueError(
                f"group_bar_side must be 'top' or 'bottom'; got {group_bar_side!r}"
            )
        if freq_style not in ("auto", "heatmap", "bar"):
            raise ValueError(
                f"freq_style must be 'auto', 'heatmap' or 'bar'; got {freq_style!r}"
            )
        self._sample_groups = {
            "by": by,
            "gap": gap,
            "show_titles": show_titles,
            "title_fontsize": title_fontsize,
            "title_align": title_align,
            "show_n": show_n,
            "freq": freq,
            "freq_style": freq_style,
            "freq_suffix": freq_suffix,
            "freq_size": freq_size,
            "freq_annot": freq_annot,
            "show_group_bar": show_group_bar,
            "group_bar_side": group_bar_side,
            "group_bar_cmap": group_bar_cmap,
        }
        return self

    def _build_auto_group_track(self) -> CategoricalTrack | None:
        """Build the default coloured group strip for ``group_samples()`` unless
        suppressed or already provided by an explicit ``CategoricalTrack``."""
        scfg = self._sample_groups
        if not scfg or not scfg.get("show_group_bar", True):
            return None
        by = scfg["by"]
        if by not in self.sample_metadata.columns:
            return None
        if any(isinstance(t, CategoricalTrack) and t.name == by for t in self.tracks):
            return None
        series = self.sample_metadata[by]
        column_cmap = scfg.get("group_bar_cmap")
        if not column_cmap:
            column_cmap = self.color_manager.generate_categorical_cmap(
                series, default_palette="Set2"
            )
        track = CategoricalTrack(
            series.to_frame().T,
            column_cmap,
            by,
            side=scfg.get("group_bar_side", "top"),
            line_color=self.line_color,
            linewidths=0,
            ytick_fontsize=self.ytick_fontsize,
            size=0.8,
        )
        track.summary_info = self._column_info(series, by, "sample_metadata")
        return track

    def _group_freq_tracks(self) -> list[Track]:
        """One frequency track per sample section, for ``group_samples(freq=True)``.

        Built by ``render()``, when every ``add_freq()`` call is known. Section
        order; the tracks are not registered.
        """
        group_config = self._sample_groups
        if not (group_config and group_config["freq"]):
            return []
        sections = self._axis_sections("sample")
        columns = [f"{label}{group_config['freq_suffix']}" for label, _ in sections]
        missing = [c for c in columns if c not in self.feature_metadata.columns]
        if missing:
            raise ValueError(
                f"group_samples(freq=True) needs feature_metadata columns "
                f"{missing}. Compute per-group frequencies first, e.g. "
                "pt.add_freq(groups={'LUAD': luad_subset, ...})."
            )

        freq_bars = [t for t in self.tracks if hasattr(t, "_freq_bar_options")]
        style = group_config["freq_style"]
        if style == "auto":
            style = "bar" if freq_bars else "heatmap"
        size = group_config["freq_size"]

        if style == "heatmap":
            tracks: list[Track] = []
            for column in columns:
                strip = FreqTrack(
                    self.feature_metadata[[column]],
                    line_color=self.line_color,
                    annot=group_config["freq_annot"],
                    vmin=0.0,
                    vmax=1.0,
                )
                strip.size = 1.0 if size is None else size
                tracks.append(strip)
            return tracks

        options = (
            freq_bars[0]._freq_bar_options
            if freq_bars
            else {"kwargs": {}, "color_by_class": None}
        )
        kwargs = dict(options["kwargs"])
        if not group_config["freq_annot"]:
            kwargs["bar_value"] = False
        if kwargs.get("vmax") is not None:
            largest = self.feature_metadata[columns].max().max() * 100
            kwargs["vmax"] = np.nanmax([kwargs["vmax"], largest])
        if size is not None:
            kwargs["size"] = size
        elif "size" not in kwargs:
            all_columns = [*columns, *(t.label for t in freq_bars)]
            kwargs["size"] = self._freq_bar_size(all_columns, kwargs.get("fontsize", 8))

        # A label can come back in a later section; its column covers them all.
        positions: dict[str, list] = {}
        for column, (_label, section) in zip(columns, sections):
            positions.setdefault(column, []).extend(section)
        by_column = dict(
            zip(
                positions,
                self._freq_bar_tracks(
                    list(positions),
                    "right",
                    kwargs,
                    color_by_class=options["color_by_class"],
                    sample_ids={
                        column: self.pivot_table.columns[section]
                        for column, section in positions.items()
                    },
                ),
            )
        )
        return [by_column[column] for column in columns]

    @staticmethod
    def _match_freq_bar_width(tracks: list[Track], group_freq: list[Track]) -> list:
        """``tracks`` with the ``add_freq(style="bar")`` ones as wide as the bars
        of the sample groups, unless their ``size=`` was given. Resized tracks
        are copies, so that rendering again starts from the same sizes."""
        if not (group_freq and isinstance(group_freq[0], BarTrack)):
            return tracks
        resized = []
        for track in tracks:
            options = getattr(track, "_freq_bar_options", None)
            if options and "size" not in options["kwargs"]:
                track = copy.copy(track)
                track.size = group_freq[0].size
            resized.append(track)
        return resized

    @staticmethod
    def _group_runs(labels: list) -> list[tuple]:
        """Contiguous runs of equal labels → list of (label, start, end)."""
        runs = []
        start = 0
        n = len(labels)
        for i in range(1, n + 1):
            if i == n or labels[i] != labels[start]:
                runs.append((labels[start], start, i))
                start = i
        return runs

    def _axis_sections(self, axis: str) -> list[tuple]:
        """Contiguous group sections along an axis → list of (label, positions).

        ``positions`` are integer positions into the matrix rows (feature) or
        columns (sample) in their current order. A single ``(None, all)`` section
        when that axis is not grouped."""
        if axis == "sample":
            cfg = self._sample_groups
            order = list(self.pivot_table.columns)
            n = len(order)
            if not cfg:
                return [(None, np.arange(n))]
            labels = self.sample_metadata.loc[order, cfg["by"]].tolist()
        else:
            cfg = self._feature_groups
            order = list(self.pivot_table.index)
            n = len(order)
            if not cfg:
                return [(None, np.arange(n))]
            labels = self.feature_metadata.loc[order, cfg["by"]].tolist()
        return [
            (label, np.arange(start, end))
            for label, start, end in self._group_runs(labels)
        ]

    def render(
        self,
        fig=None,
        *,
        main_width: float | None = None,
        main_height: float | None = None,
        legend_width: float | None = None,
        legend_ncols: int | Literal["auto"] = 1,
        legend_pad: float = 1,
        colorbar_width: float = 0.55,
        wspace: float | None = None,
        hspace: float | None = None,
        show_sample_labels: bool | None = None,
        feature_labels=None,
        sample_labels=None,
        feature_gutter_size: float | None = None,
        sample_gutter_size: float = 3.0,
        show_altered_summary: bool = False,
    ) -> OncoPlot:
        """Derive the layout from registered tracks and draw them in one pass.

        The sole draw path. Groups registered tracks by ``side`` and builds a
        GridSpec whose rows are ``[top..] + main + [bottom..]`` and columns are
        ``[left..] + main + [right..] + legend``; sample-aligned tracks (top/
        bottom) share the matrix width, feature-aligned tracks (left/right) share
        its height. The convenience methods (``mutation_heatmap`` / ``plot_freq``
        / ``plot_bar`` / ``plot_categorical_metadata`` / ``plot_numeric_metadata``
        / ``numeric_heatmap``) only register tracks; this method draws them.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, optional
            Existing figure to draw into. If *None*, a new figure is created via
            ``plt.figure`` (the only remaining global-pyplot touch; pass ``fig``
            to embed the oncoplot in a larger figure).
        main_width, main_height : float, optional
            Relative size of the main matrix column / row. Default to
            ``width_ratios[0]`` / ``height_ratios[-1]`` from ``set_config``.
        legend_width : float, optional
            Relative width of the legend area. By default it is 3 for one legend
            column, and as wide as the text needs for several columns: the
            figure then gets wider, so that the matrix keeps its size. The
            figure is never widened if you set this or pass your own ``fig``.
        legend_ncols : int or "auto", default 1
            Number of legend columns. ``"auto"`` opens a new column whenever the
            current one is full; use it when many annotation tracks or
            categories make the legend taller than the matrix.
        legend_pad : float, default 1
            Relative width of an explicit empty spacer column inserted between the
            right-side tracks and the legend. Use 0 to remove the spacer.
        colorbar_width : float, default 0.55
            Width (axes fraction) of the stacked numeric colorbars drawn in the
            legend area for tracks with ``colorbar="legend"``.
        wspace, hspace : float, optional
            Inter-axis spacing; default to the configured ``self.wspace`` /
            ``self.hspace``.
        show_altered_summary : bool, default False
            Write e.g. ``Altered in 898 of 958 samples (93.7%)`` above the plot:
            how many of the displayed samples have a mutation in at least one
            displayed gene. Cells an ``ObservationMask`` marks unobserved do not
            count as mutated. The figure gets taller if the top margin has no
            room, unless you pass your own ``fig``. A continuous matrix has no
            mutated cells to count, so it gets a warning and no text.

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining.
        """
        main_tracks = [t for t in self.tracks if t.side == "main"]
        if not main_tracks:
            raise ValueError("No main track registered; call .main() before render().")

        top = [t for t in self.tracks if t.side == "top"]
        bottom = [t for t in self.tracks if t.side == "bottom"]
        left = [t for t in self.tracks if t.side == "left"]
        right = [t for t in self.tracks if t.side == "right"]

        group_freq = self._group_freq_tracks()
        left = self._match_freq_bar_width(left, group_freq)
        right = self._match_freq_bar_width(right, group_freq)
        group_freq_bars = [t for t in group_freq if isinstance(t, BarTrack)]

        auto_group_track = self._build_auto_group_track()
        self._last_auto_group_track = auto_group_track
        if auto_group_track is not None:
            if auto_group_track.side == "top":
                top = [*top, auto_group_track]
            else:
                bottom = [auto_group_track, *bottom]
        render_tracks = [
            *self.tracks,
            *([auto_group_track] if auto_group_track is not None else []),
        ]

        main_track = main_tracks[0]
        # A continuous main matrix has a colorbar, not categorical swatches: put
        # it in the (otherwise empty) legend column instead of an inset.
        numeric_main = isinstance(main_track, NumericMatrixTrack)
        if numeric_main:
            main_track.cbar = False

        main_w = self.width_ratios[0] if main_width is None else main_width
        main_h = self.height_ratios[-1] if main_height is None else main_height
        owns_figure = fig is None
        if owns_figure:
            fig = plt.figure(figsize=self.figsize)
            # op.fig.suptitle("...") reuses this text, so a long title wraps.
            fig.suptitle("", wrap=True)
        self.fig = fig
        may_widen_figure = owns_figure and legend_width is None
        if legend_width is None:
            legend_width = self._LEGEND_COLUMN_WIDTH
        wspace = self.wspace if wspace is None else wspace
        hspace = self.hspace if hspace is None else hspace

        # Sample (column) tick labels are unreadable for large cohorts; auto-hide
        # them past _SAMPLE_LABEL_LIMIT unless the caller forces show_sample_labels.
        sample_labels_auto = show_sample_labels is None
        if show_sample_labels is None:
            show_sample_labels = self.pivot_table.shape[1] <= self._SAMPLE_LABEL_LIMIT

        # Gene / sample names live in dedicated gutter blocks (default = matrix
        # index, or a positional list-like override). The matrix hands off its
        # own gene labels so they can't overflow into a left track.
        feature_labels = self._resolve_labels(
            feature_labels, self.pivot_table.index, "feature"
        )
        sample_labels = self._resolve_labels(
            sample_labels, self.pivot_table.columns, "sample"
        )
        original_yticklabels = getattr(main_track, "yticklabels", False)
        show_feature_labels = bool(original_yticklabels)
        main_track.yticklabels = False
        self._render_info = {
            "show_sample_labels": bool(show_sample_labels),
            "sample_labels_auto_hidden": bool(
                sample_labels_auto and not show_sample_labels
            ),
            "show_feature_labels": show_feature_labels,
        }
        if group_freq:
            self._render_info["sample_group_freq_style"] = (
                "bar" if group_freq_bars else "heatmap"
            )
        self._sample_gutter_axes = []  # collected by the layout, restyled by add_xticklabel

        self._pin_bar_scales(top, bottom, left, [*group_freq_bars, *right])
        axes_before = set(fig.axes)

        # Size the left gutter between any left-side tracks/titles and the main
        # matrix from the actual rendered text widths of BOTH feature names and
        # horizontal top/bottom track row labels (CategoricalTrack / NumericTrack
        # / BarTrack ticks). Right-aligned labels stay completely inside this
        # corridor so bottom sample-metadata titles never collide with rotated
        # left-track column titles. Overridable via feature_gutter_size.
        has_horizontal_left_labels = any(
            isinstance(t, (CategoricalTrack, NumericTrack)) for t in (*top, *bottom)
        )
        show_ft = bool(self._feature_groups and self._feature_groups["show_titles"])
        reserve_left_gutter = bool(
            show_feature_labels or ((left or show_ft) and has_horizontal_left_labels)
        )
        if feature_gutter_size is None:
            other_width_sum = (
                sum(t.size for t in left)
                + main_w
                + sum(t.size for t in [*group_freq_bars, *right])
                + (legend_pad if legend_pad > 0 else 0)
                + legend_width
                + (1.0 if show_ft else 0.0)
            )
            req_pt = self._estimate_left_gutter_pt(
                feature_labels=feature_labels,
                show_feature_labels=show_feature_labels,
                top=top,
                bottom=bottom,
            )
            feature_gutter_size = self._pts_to_width_ratio(
                req_pt, fig, other_width_sum, min_ratio=1.2
            )

        layout = (
            self._render_sectioned
            if (self._feature_groups or self._sample_groups)
            else self._render_simple
        )
        layout_options = {"group_freq": group_freq} if group_freq else {}
        try:
            layout(
                fig,
                main_track,
                top,
                bottom,
                left,
                right,
                main_w=main_w,
                main_h=main_h,
                legend_width=legend_width,
                legend_pad=legend_pad,
                wspace=wspace,
                hspace=hspace,
                show_sample_labels=show_sample_labels,
                show_feature_labels=show_feature_labels,
                reserve_left_gutter=reserve_left_gutter,
                feature_labels=feature_labels,
                sample_labels=sample_labels,
                feature_gutter_size=feature_gutter_size,
                sample_gutter_size=sample_gutter_size,
                **layout_options,
            )
        finally:
            main_track.yticklabels = original_yticklabels

        # legends: single source of truth, gathered from every track —
        # categorical swatches plus any numeric tracks set to colorbar="legend".
        self.clear_legends()
        other_legends = {
            name
            for track in render_tracks
            if not isinstance(track, BarTrack)
            for name in track.legend_entries() or {}
        }
        for track in render_tracks:
            if getattr(track, "_shares_main_cmap", False) and not numeric_main:
                continue
            for name, color_dict in (track.legend_entries() or {}).items():
                # A bar labelled e.g. "Mutation" must not replace that legend.
                if isinstance(track, BarTrack) and name in other_legends:
                    name = f"{name} (bar)"
                self.add_legend(name, color_dict)
            spec = (
                track.colorbar_legend() if hasattr(track, "colorbar_legend") else None
            )
            if spec:
                self.legend_manager.add_numeric_legend(
                    spec["label"], spec["colormap"], spec["vmin"], spec["vmax"]
                )

        lm = self.legend_manager
        if numeric_main and not lm.legend_dict and not lm.numeric_legends:
            # CNV-only oncoplot: a full colorbar fills the empty legend column,
            # anchored west so the thin (aspect-constrained) bar hugs the matrix.
            cbar = main_track.draw_colorbar(self.ax_legend)
            cbar.ax.set_anchor("W")
        else:
            if numeric_main:
                # combined plot: the matrix scale joins the stacked legend colorbars
                lm.add_numeric_legend(
                    "value", main_track.cmap, main_track._vmin, main_track._vmax
                )
            column_width = self._LEGEND_COLUMN_WIDTH
            self.plot_all_legends(
                legend_ncols=legend_ncols,
                column_width=column_width / max(column_width, legend_width),
                colorbar_width=colorbar_width,
            )
            self._make_room_for_legend_columns(may_widen_figure)

        if show_altered_summary:
            if numeric_main:
                warnings.warn(
                    "show_altered_summary=True was ignored: the main matrix is "
                    "continuous, so no cell is mutated or wild type. Use "
                    "main(kind='mutation') with a categorical table, e.g. from "
                    "to_binary_table(threshold=...).",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                drawn_axes = [ax for ax in fig.axes if ax not in axes_before]
                self._draw_altered_summary(drawn_axes, may_grow_figure=owns_figure)
        return self

    def _altered_samples(self) -> pd.Series:
        """Per displayed sample: is any displayed, observed gene mutated?"""
        table = self.pivot_table
        altered = pd.DataFrame(table.to_binary_table()).astype(bool)
        # Blank cells and the text "False" are drawn as wild type.
        altered &= ~pd.DataFrame(table).isin(["", "False"])
        mask = getattr(table, "observation_mask", None)
        if mask is not None:
            observed = mask.to_frame().reindex(
                index=altered.index, columns=altered.columns, fill_value=False
            )
            altered &= observed.astype(bool)
            n_unassessed = int((~observed.astype(bool)).all(axis=0).sum())
            if n_unassessed:
                warnings.warn(
                    f"{n_unassessed} of {altered.shape[1]} samples have no observed "
                    "gene in this plot. The altered-samples text counts them in its "
                    "total, which lowers the percentage; drop these samples if they "
                    "should not count.",
                    UserWarning,
                    stacklevel=4,
                )
        return altered.any(axis=0)

    def _draw_altered_summary(self, axes: list, may_grow_figure: bool) -> None:
        """Write the altered-samples text right above everything in ``axes``.

        Room for a figure title of two lines is kept above it; a figure of our
        own gets taller for that, and the plot keeps its size in inches.
        """
        fig = self.fig
        altered = self._altered_samples()
        n_altered, n_total = int(altered.sum()), len(altered)
        fraction = n_altered / n_total if n_total else 0.0
        self._render_info["altered_samples"] = n_altered
        self._render_info["altered_fraction"] = fraction

        point = fig.dpi / 72
        fontsize, gap = 11, 5.0
        boxes = [ax.get_tightbbox() for ax in axes]
        content_top = max(box.y1 for box in boxes if box is not None) / point
        needed = content_top + gap + self._LINE_HEIGHT * fontsize
        page = fig.get_figheight() * 72
        if may_grow_figure:
            missing = needed + self._figure_title_pt(fig) - page
            if missing > 0:
                margins, height = fig.subplotpars, page + missing
                bottom = margins.bottom * page / height
                top = 1 - ((1 - margins.top) * page + missing) / height
                fig.set_figheight(height / 72)
                fig.subplots_adjust(bottom=bottom, top=top)
        elif needed > page:
            warnings.warn(
                "The altered-samples text runs past the top of the figure. Leave "
                "out fig= so that render() makes room, or call "
                "fig.subplots_adjust(top=0.8) before render().",
                UserWarning,
                stacklevel=3,
            )

        # Tied to the matrix, so that later margin changes move both.
        first, last = self._matrix_axes[0], self._matrix_axes[-1]
        text = fig.text(
            0,
            1,
            f"Altered in {n_altered} of {n_total} samples ({fraction:.1%})",
            transform=offset_copy(
                first.transAxes,
                fig,
                x=(last.bbox.x1 - first.bbox.x0) / 2 / point,
                y=content_top + gap - first.bbox.y1 / point,
                units="points",
            ),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=TEXT_COLOR,
        )
        text.set_gid("altered_summary")

    # Relative width of one legend column; longer texts widen a column.
    _LEGEND_COLUMN_WIDTH = 3

    def _make_room_for_legend_columns(self, may_widen_figure: bool) -> None:
        """Widen the legend area, and the figure with it, to the drawn columns.

        Everything left of the legend keeps its size in inches. If the figure
        must stay as it is, warn when a column runs past its right edge.
        """
        fig = self.fig
        needed_width = self.legend_manager.drawn_width  # in the axis' x units
        legend_width = self.ax_legend.get_xlim()[1]
        ratios = self.gs.get_width_ratios()
        needed_ratio = ratios[-1] * needed_width / legend_width
        if needed_ratio <= ratios[-1]:
            return
        if not may_widen_figure:
            legend_end_px, _ = self.ax_legend.transData.transform((needed_width, 0))
            if legend_end_px > fig.bbox.x1 + 1:
                warnings.warn(
                    "The legend columns run past the right edge of the figure. "
                    "Leave out legend_width= and fig= so that render() widens the "
                    "figure, or use a wider figure or fewer legend columns.",
                    UserWarning,
                    stacklevel=3,
                )
            return
        margins, figure_width = fig.subplotpars, fig.get_figwidth()
        left = margins.left * figure_width
        right = (1 - margins.right) * figure_width
        grid = figure_width - left - right
        grid *= 1 + (needed_ratio - ratios[-1]) / sum(ratios)
        new_width = left + grid + right
        self.gs.set_width_ratios([*ratios[:-1], needed_ratio])
        fig.set_figwidth(new_width)
        fig.subplots_adjust(left=left / new_width, right=1 - right / new_width)
        self.ax_legend.set_xlim(0, needed_width)

    _SUMMARY_TOP_FEATURES = 20

    def _plot_summary(self, dpi: float) -> dict:
        """OncoPlot facts for :meth:`BasePlot.summary`: matrix shape, fill,
        top features, hidden labels, tracks and estimated cell size."""
        table = self.pivot_table
        n_features, n_samples = table.shape
        main_track = next((t for t in self.tracks if t.side == "main"), None)
        numeric_main = isinstance(main_track, NumericMatrixTrack)
        values = pd.DataFrame(table)
        if numeric_main:
            numeric = values.apply(pd.to_numeric, errors="coerce")
            drawn = numeric.notna() & numeric.ne(0)
        else:
            drawn = pd.DataFrame(table.to_binary_table()).astype(bool)
        obs_mask = getattr(table, "observation_mask", None)
        if obs_mask is not None:
            observed = (
                obs_mask.to_frame()
                .reindex(index=drawn.index, columns=drawn.columns)
                .fillna(False)
                .astype(bool)
            )
            drawn = drawn & observed
            n_observed = int(observed.to_numpy().sum())
            n_unobserved = int((~observed).to_numpy().sum())
            obs_per_feature = observed.sum(axis=1)
            feature_fraction = (
                drawn.sum(axis=1).div(obs_per_feature.replace(0, np.nan)).fillna(0.0)
            )
        else:
            n_observed = int(drawn.size)
            n_unobserved = 0
            feature_fraction = (
                drawn.mean(axis=1) if n_samples else pd.Series(0.0, index=drawn.index)
            )
        n_drawn = int(drawn.to_numpy().sum())
        top = feature_fraction.sort_values(ascending=False, kind="stable").head(
            self._SUMMARY_TOP_FEATURES
        )
        record: dict = {
            "matrix_kind": "numeric" if numeric_main else "mutation",
            "n_features": int(n_features),
            "n_samples": int(n_samples),
            "n_nonempty_cells": n_drawn,
            "fill_fraction": (n_drawn / n_observed) if n_observed else 0.0,
            "features": [str(f) for f in table.index[: self._SUMMARY_TOP_FEATURES]],
            "top_features": [
                {"feature": str(name), "fraction_samples_nonempty": float(value)}
                for name, value in top.items()
            ],
            "tracks": [
                {
                    "side": t.side,
                    "type": type(t).__name__,
                    **getattr(t, "summary_info", {}),
                    **self._median_record(t),
                }
                for t in (
                    [
                        *self.tracks,
                        *(
                            [self._last_auto_group_track]
                            if self._last_auto_group_track is not None
                            else []
                        ),
                    ]
                )
            ],
            "feature_group_by": str(self._feature_groups["by"])
            if self._feature_groups
            else None,
            "feature_groups": [
                str(label) for label, _ in self._axis_sections("feature")
            ]
            if self._feature_groups
            else None,
            "sample_group_by": str(self._sample_groups["by"])
            if self._sample_groups
            else None,
            "sample_groups": [str(label) for label, _ in self._axis_sections("sample")]
            if self._sample_groups
            else None,
        }
        if obs_mask is not None:
            record["n_unobserved_cells"] = n_unobserved
        decoded_from = getattr(self, "decoded_from", None)
        if decoded_from:
            record["decoded_from"] = dict(decoded_from)
        record.update(getattr(self, "_render_info", {}))
        warnings_list = []
        if n_features == 0 or n_samples == 0:
            warnings_list.append(
                f"main matrix is {n_features} x {n_samples}: nothing to show"
            )
        elif n_drawn == 0:
            warnings_list.append(
                "main matrix has no non-empty cell: the heatmap is blank "
                "(check filtering / variant classes)"
            )
        for track_record in record["tracks"]:
            column = track_record.get("column")
            n_values = track_record.get("n_values", 0)
            if column is None or not n_values:
                continue
            n_missing = track_record["n_missing"]
            if n_missing == n_values:
                warnings_list.append(
                    f"{track_record['side']} track {column!r} is entirely missing "
                    "(NaN): drawn blank"
                )
            elif n_missing / n_values > 0.5:
                warnings_list.append(
                    f"{track_record['side']} track {column!r} is missing for "
                    f"{n_missing} of {n_values} items"
                )
            elif track_record["n_distinct"] == 1 and n_values > 1:
                warnings_list.append(
                    f"{track_record['side']} track {column!r} has a single value: "
                    "it carries no information"
                )
        if record.get("sample_labels_auto_hidden"):
            warnings_list.append(
                f"sample labels auto-hidden ({n_samples} samples > "
                f"{self._SAMPLE_LABEL_LIMIT}); pass render(show_sample_labels=True) "
                "to force them"
            )
        ax = getattr(self, "ax_heatmap", None)
        sectioned = bool(self._feature_groups or self._sample_groups)
        # Sectioned layouts split the matrix over several axes, so the first
        # axes alone cannot give a per-cell size; only estimate the simple case.
        if ax is not None and n_samples and n_features and not sectioned:
            bbox = ax.get_window_extent().transformed(
                self.fig.dpi_scale_trans.inverted()
            )
            cell_w = bbox.width * dpi / n_samples
            cell_h = bbox.height * dpi / n_features
            record["cell_size_px"] = [round(cell_w, 2), round(cell_h, 2)]
            if cell_w < 1:
                warnings_list.append(
                    f"each sample column is ~{cell_w:.2f} px wide at {dpi:g} dpi; "
                    "cells may not be individually visible (raise figsize/dpi "
                    "or plot fewer samples)"
                )
        record["warnings"] = warnings_list
        return record

    def _median_record(self, track: Track) -> dict:
        """The medians a bar track draws, one per sample group."""
        if not (isinstance(track, BarTrack) and track.show_median):
            return {}

        def median(part: BarTrack) -> float | None:
            value = part.median()
            return None if np.isnan(value) else value

        if not self._sample_groups:
            return {"median": median(track)}
        return {
            "group_medians": [
                {"group": str(label), "median": median(track.subset(samp=positions))}
                for label, positions in self._axis_sections("sample")
            ]
        }

    @staticmethod
    def _resolve_labels(override, default, kind: str) -> list:
        """Default to the matrix axis index, or a positional list-like override.

        The override is applied position-for-position in matrix order, so its
        length must match the axis (fail loud otherwise)."""
        if override is None:
            return list(default)
        override = list(override)
        if len(override) != len(default):
            raise ValueError(
                f"{kind}_labels has length {len(override)}, "
                f"expected {len(default)} ({kind}s in the matrix)."
            )
        return override

    @staticmethod
    def _draw_label_gutter(
        ax, labels, *, axis: str, n: int, fontsize: int = 8, rotation: float = 90
    ) -> None:
        """Draw axis labels in a dedicated cell — the "block".

        Labels are anchored to the cell edge that touches the matrix and drawn
        with ``ax.text`` (not tick labels, which overflow toward the neighbour):
        - ``axis="y"`` (features): right-aligned at the cell's right edge so
          names hug the matrix and extend left into the (own) cell;
        - ``axis="x"`` (samples): anchored to the cell's top edge so names hang
          just below the matrix instead of dropping to the bottom of the gutter.
        Positions match the matrix (cell centres at ``i + 0.5``)."""
        from matplotlib.transforms import blended_transform_factory

        if axis == "y":
            ax.set_xlim(0, 1)
            ax.set_ylim(n, 0)  # inverted to match sns.heatmap row order
            trans = blended_transform_factory(ax.transAxes, ax.transData)
            for i, label in enumerate(labels):
                ax.text(
                    0.96,
                    i + 0.5,
                    str(label),
                    transform=trans,
                    ha="right",
                    va="center",
                    fontsize=fontsize,
                )
        else:
            ax.set_ylim(0, 1)
            ax.set_xlim(0, n)  # same data limits as the heatmap (cells span [i, i+1])
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            for i, label in enumerate(labels):
                ax.text(
                    i + 0.5,
                    0.96,
                    str(label),
                    transform=trans,
                    ha="center",
                    va="top",
                    rotation=rotation,
                    fontsize=fontsize,
                )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.patch.set_visible(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    @staticmethod
    def _text_width_pt(
        text: str, fontsize: float, *, fontweight: str = "normal"
    ) -> float:
        """Exact single- or multi-line maximum line width in typographic points."""
        lines = [line for line in str(text).split("\n") if line.strip()]
        if not lines:
            return 0.0
        prop = FontProperties(size=fontsize, weight=fontweight)
        return max(
            float(TextPath((0, 0), line, prop=prop).get_extents().width)
            for line in lines
        )

    @staticmethod
    def _pts_to_width_ratio(
        req_pt: float,
        fig,
        other_width_sum: float,
        *,
        min_ratio: float = 0.6,
        max_frac: float = 0.45,
    ) -> float:
        """Convert a horizontal requirement in points to GridSpec width-ratio units."""
        sp = fig.subplotpars
        usable_pt = max(fig.get_figwidth() * (sp.right - sp.left) * 72.0, 1.0)
        frac = min(max(req_pt, 0.0) / usable_pt, max_frac)
        ratio = other_width_sum * frac / max(1.0 - frac, 1e-6)
        return max(min_ratio, ratio)

    @classmethod
    def _estimate_left_gutter_pt(
        cls,
        *,
        feature_labels,
        show_feature_labels: bool,
        top: list[Track],
        bottom: list[Track],
    ) -> float:
        """Estimate required horizontal width (points) left of the main matrix.

        Covers both feature tick labels drawn in the gutter and left-protruding
        row labels of top/bottom horizontal tracks so bottom sample-metadata
        labels never collide with rotated left-track column titles.
        """
        req_pt = 0.0
        if show_feature_labels and feature_labels:
            feat_pt = max(cls._text_width_pt(lbl, 10) for lbl in feature_labels)
            req_pt = max(req_pt, feat_pt + 10.0)
        for track in (*top, *bottom):
            if isinstance(track, (CategoricalTrack, NumericTrack)):
                fs = getattr(track, "ytick_fontsize", 10)
                labels = list(track.data.index)
                if labels:
                    track_pt = max(cls._text_width_pt(lbl, fs) for lbl in labels)
                    # Tick pad (~7 pt) + clean separation (~9 pt) from left tracks.
                    req_pt = max(req_pt, track_pt + 16.0)
            elif isinstance(track, BarTrack):
                vmax = track._axis_max()
                tick_str = f"{int(round(vmax))}" if vmax >= 1 else "1.0"
                tick_pt = cls._text_width_pt(tick_str, track.fontsize)
                req_pt = max(req_pt, tick_pt + 12.0)
        return req_pt

    # Height of one text line relative to its font size.
    _LINE_HEIGHT = 1.3

    @classmethod
    def _bar_label_pt(cls, track: Track) -> float:
        """Height of the free row that keeps a bar label off its neighbour."""
        if not (isinstance(track, BarTrack) and track.label):
            return 0.0
        return cls._LINE_HEIGHT * track.ylabel_size + plt.rcParams["axes.titlepad"]

    @classmethod
    def _track_rows(
        cls,
        height_ratios: list[float],
        label_rows: dict[int, float],
        tracks: list[Track],
        last_is_free: bool = True,
    ) -> list[int]:
        """Append one row per track; return the row numbers.

        A bar label is drawn outside its track, on the side away from the
        matrix. If another row comes next on that side, a free row in between
        (``label_rows``: row number to height in points) keeps the label off it.
        """
        rows = []
        for i, track in enumerate(tracks):
            above = track.side == "top"
            has_neighbour = i > 0 if above else i < len(tracks) - 1 or not last_is_free
            label_pt = cls._bar_label_pt(track) if has_neighbour else 0.0
            if label_pt and above:
                label_rows[len(height_ratios)] = label_pt
                height_ratios.append(0.0)
            rows.append(len(height_ratios))
            height_ratios.append(track.size)
            if label_pt and not above:
                label_rows[len(height_ratios)] = label_pt
                height_ratios.append(0.0)
        return rows

    @staticmethod
    def _resolve_rows(ratios: list[float], points: dict[int, float], fig) -> list:
        """Height ratios that give each row in ``points`` that many points."""
        if not points:
            return ratios
        usable = (
            fig.get_figheight() * 72 * (fig.subplotpars.top - fig.subplotpars.bottom)
        )
        flexible = sum(r for row, r in enumerate(ratios) if row not in points)
        # On a tiny figure the matrix still keeps most of the height.
        fixed = min(sum(points.values()), 0.45 * usable)
        shrink = fixed / sum(points.values())
        ratio_per_point = flexible / (usable - fixed)
        return [
            points[row] * shrink * ratio_per_point if row in points else ratio
            for row, ratio in enumerate(ratios)
        ]

    @classmethod
    def _figure_title_pt(cls, fig) -> float:
        """Height a figure title of two lines takes from the top of the page."""
        title_size = FontProperties(size=plt.rcParams["figure.titlesize"])
        return (
            0.02 * fig.get_figheight() * 72  # matplotlib's distance to the edge
            + 2 * cls._LINE_HEIGHT * title_size.get_size_in_points()
        )

    @staticmethod
    def _title_ruler(fig, fontsize: float) -> Callable[[str], float]:
        """Function that measures a group title, as ``fig`` draws it, in points.

        Font hinting makes the same text up to 4% wider at another resolution,
        and the figure is usually saved at a different one."""
        probe = Text(fontsize=fontsize, fontweight="bold")
        probe.set_figure(fig)

        @lru_cache(maxsize=None)
        def width_pt(text: str) -> float:
            probe.set_text(text)
            return 1.04 * float(probe.get_window_extent().width) * 72 / fig.dpi

        return width_pt

    @staticmethod
    def _wrap_title(text: str, room: float, width_pt: Callable[[str], float]) -> str:
        """Break ``text`` after spaces, ``-``, ``_`` or ``/`` to fit ``room``."""
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for word in re.split(r"(?<=[\s\-_/])(?=\S)", paragraph):
                if line and width_pt((line + word).rstrip()) > room:
                    lines.append(line.rstrip())
                    line = ""
                line += word
            lines.append(line.rstrip())
        return "\n".join(lines)

    @classmethod
    def _place_group_titles(
        cls,
        titles: list[str],
        spans: list[tuple],
        limits: tuple,
        group_config: dict,
        width_pt: Callable[[str], float],
    ) -> list[_PlacedTitle]:
        """Break group titles into lines and stack them so that none overlap.

        A title that fits its section, in one or more lines, goes next to the
        matrix. One that does not may run past its section, in a lane further
        out, and still starts or ends where its section does. How many lines a
        title may take before it runs past its section is chosen to keep the
        stack low and the titles at their sections.

        ``spans`` are the sections and ``limits`` the range titles may use, all
        in points along the axis; ``width_pt`` measures a text.
        """
        fontsize = group_config["title_fontsize"]
        title_align = group_config["title_align"]
        clearance = fontsize  # less than this reads as one phrase
        gap = spans[1][0] - spans[0][1] if len(spans) > 1 else clearance

        def n_lines(text: str) -> int:
            return text.count("\n") + 1

        def position(anchor: str, start: float, end: float, width: float) -> float:
            share = {"start": 0.0, "center": 0.5, "end": 1.0}[anchor]
            return start + share * (end - start - width)

        def run_past(title: str, start: float, end: float) -> tuple[str, str]:
            """Text and anchor of a title that may leave its section."""
            before, after = end - limits[0], limits[1] - start
            both = 2 * min(before, after) - (end - start)
            options = []
            for anchor, room in (("start", after), ("center", both), ("end", before)):
                text = cls._wrap_title(title, room, width_pt)
                cost = n_lines(text) + 2 * (anchor != title_align)
                options.append((width_pt(text) > room, cost, text, anchor))
            return min(options)[2:]

        def place(max_lines: int) -> tuple[float, list[_PlacedTitle]]:
            """Titles with at most ``max_lines`` inside a section, and a cost."""
            cost = 0.0
            texts, boxes, shifts, outside = [], [], [], []
            for title, (start, end) in zip(titles, spans):
                room = end - start + gap - clearance
                text, anchor = cls._wrap_title(title, room, width_pt), title_align
                outside.append(width_pt(text) > room or n_lines(text) > max_lines)
                if outside[-1]:
                    text, anchor = run_past(title, start, end)
                    cost += 1 + 2 * (anchor != title_align)
                width = width_pt(text)
                box_start = position(anchor, start, end, width)
                box_start = max(min(box_start, limits[1] - width), limits[0])
                texts.append(text)
                boxes.append((box_start, box_start + width))
                shifts.append(box_start - position(title_align, start, end, width))

            def clear(i: int, j: int) -> bool:
                first, second = sorted([boxes[i], boxes[j]])
                return first[1] + clearance <= second[0] + 1e-6

            lanes: list[list[int]] = []
            for i in sorted(range(len(titles)), key=lambda i: outside[i]):
                free = (lane for lane in lanes if all(clear(i, j) for j in lane))
                lane = next(free, None)
                if lane is None:
                    lanes.append(lane := [])
                lane.append(i)

            placed, lines_below = {}, 0
            for number, lane in enumerate(lanes):
                depth = lines_below * cls._LINE_HEIGHT * fontsize
                for i in lane:
                    placed[i] = _PlacedTitle(
                        texts[i], *boxes[i], shifts[i], number, depth
                    )
                lines_below += max(n_lines(texts[i]) for i in lane)
            return cost + lines_below, [placed[i] for i in range(len(titles))]

        return min(map(place, range(1, 6)), key=lambda candidate: candidate[0])[1]

    @classmethod
    def _titles_depth_pt(cls, placed: list[_PlacedTitle], group_config: dict) -> float:
        """Space the placed titles take, measured away from the matrix."""
        line_pt = cls._LINE_HEIGHT * group_config["title_fontsize"]
        return max(t.depth + (t.text.count("\n") + 1) * line_pt for t in placed)

    # Group titles stay this far from the edge of the page.
    _PAGE_EDGE_PT = 4.0

    def _place_sample_titles(
        self,
        sections: list[tuple],
        spans: list[tuple],
        bar_labels: list[tuple[BarTrack, float, float]],
    ) -> list[_PlacedTitle]:
        """Texts and places of the sample-group titles, above the top tracks.

        With ``show_n`` the titles read ``LUAD (n=424)``, or have every count on
        a second line if one section is narrower than that. If a title would
        reach the label of a bar, all of them are lifted above it.

        ``bar_labels`` lists each bar with a label above it, the centre of that
        label and how far the bar ends below the titles (both in points).
        """
        group_config = self._sample_groups
        width_pt = self._title_ruler(self.fig, group_config["title_fontsize"])
        titles = [str(label) for label, _pos in sections]
        if group_config["show_n"]:
            counts = [f"(n={len(pos)})" for _label, pos in sections]
            one_line = [f"{title} {count}" for title, count in zip(titles, counts)]
            fits = all(
                width_pt(title) <= end - start
                for title, (start, end) in zip(one_line, spans)
            )
            titles = (
                one_line
                if fits
                else [f"{title}\n{count}" for title, count in zip(titles, counts)]
            )

        limits = (
            self._PAGE_EDGE_PT,
            self.fig.get_figwidth() * 72 - self._PAGE_EDGE_PT,
        )
        placed = self._place_group_titles(titles, spans, limits, group_config, width_pt)

        lift = 0.0
        for bar, centre, distance in bar_labels:
            size = bar.ylabel_size
            reach = self._text_width_pt(bar.title, size) / 2 + size
            if any(
                title.lane == 0
                and title.start < centre + reach
                and centre - reach < title.end
                for title in placed
            ):
                lift = max(lift, 1.5 * size - distance)
        return [title._replace(depth=title.depth + lift) for title in placed]

    def _render_simple(
        self,
        fig,
        main_track,
        top,
        bottom,
        left,
        right,
        *,
        main_w,
        main_h,
        legend_width,
        legend_pad,
        wspace,
        hspace,
        show_sample_labels=True,
        show_feature_labels=True,
        reserve_left_gutter=None,
        feature_labels=None,
        sample_labels=None,
        feature_gutter_size=3.0,
        sample_gutter_size=3.0,
    ) -> None:
        """Ungrouped layout: one cell per track along each axis.

        (``show_sample_labels`` is accepted for a uniform layout interface; the
        ungrouped path draws sample tick labels only via ``add_xticklabel()``.)
        """
        n_feat, n_samp = self.pivot_table.shape
        has_pad = legend_pad > 0
        if reserve_left_gutter is None:
            reserve_left_gutter = bool(show_feature_labels)
        fgut = 1 if reserve_left_gutter else 0  # feature-label / clearance gutter
        sgut = 1 if show_sample_labels else 0  # sample-label gutter row

        # Columns: [left tracks] [feature gutter?] [main] [right tracks] [pad?] [legend]
        gut_col = len(left) if fgut else None
        main_col = len(left) + fgut
        right_cols = [main_col + 1 + i for i in range(len(right))]
        legend_col = main_col + 1 + len(right) + (1 if has_pad else 0)
        width_ratios = (
            [t.size for t in left]
            + ([feature_gutter_size] if fgut else [])
            + [main_w]
            + [t.size for t in right]
            + ([legend_pad] if has_pad else [])
            + [legend_width]
        )

        # Rows: [top tracks] [main] [bottom tracks] [sample gutter?]
        height_ratios: list[float] = []
        label_rows: dict[int, float] = {}
        top_rows = self._track_rows(height_ratios, label_rows, top)
        main_row = len(height_ratios)
        height_ratios.append(main_h)
        bottom_rows = self._track_rows(
            height_ratios, label_rows, bottom, last_is_free=not sgut
        )
        sgut_row = len(height_ratios) if sgut else None
        if sgut:
            height_ratios.append(sample_gutter_size)
        height_ratios = self._resolve_rows(height_ratios, label_rows, fig)

        self.gs = GridSpec(
            len(height_ratios),
            len(width_ratios),
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            figure=fig,
        )
        self.ax_heatmap = fig.add_subplot(self.gs[main_row, main_col])
        self.ax_legend = fig.add_subplot(self.gs[main_row, legend_col])
        self._matrix_axes = [self.ax_heatmap]
        main_track.render(self.ax_heatmap)
        for row, t in [*zip(top_rows, top), *zip(bottom_rows, bottom)]:
            t.render(fig.add_subplot(self.gs[row, main_col]))
        # Registration order runs outside-in: left[0] is the outermost track.
        # Keeping track placement in the same order as width_ratios also means a
        # track's requested size applies to its own GridSpec column.
        for i, t in enumerate(left):
            t.render(fig.add_subplot(self.gs[main_row, i]))
        for i, t in enumerate(right):
            t.render(fig.add_subplot(self.gs[main_row, right_cols[i]]))

        if show_feature_labels and gut_col is not None:
            self._draw_label_gutter(
                fig.add_subplot(self.gs[main_row, gut_col]),
                feature_labels,
                axis="y",
                n=n_feat,
            )
        if sgut:
            ax = fig.add_subplot(self.gs[sgut_row, main_col])
            self._draw_label_gutter(ax, sample_labels, axis="x", n=n_samp)
            self._sample_gutter_axes.append(ax)

    @staticmethod
    def _fix_shared_scales(main_track, top, bottom, left, right) -> None:
        """Pin each non-categorical track's value range to its full data so the
        sections (which render sliced copies) stay on one consistent scale."""
        if isinstance(main_track, NumericMatrixTrack) and main_track.vmin is None:
            tbl = main_track.table
            if main_track.symmetric:
                ext = max(abs(tbl.min().min()), abs(tbl.max().max()))
                main_track.vmin, main_track.vmax = -ext, ext
            else:
                main_track.vmin = float(tbl.min().min())
                main_track.vmax = float(tbl.max().max())
        if isinstance(main_track, NumericMatrixTrack):
            # Also when vmin/vmax were given: the legend colorbar reads _vmin.
            main_track._vmin, main_track._vmax = main_track.vmin, main_track.vmax
        for t in [*top, *bottom, *left, *right]:
            if isinstance(t, NumericTrack) and t.vmin is None:
                d = t.data
                if t.cmap == "coolwarm":
                    ext = max(abs(d.min().min()), abs(d.max().max()))
                    t.vmin, t.vmax = -ext, ext
                else:
                    t.vmin, t.vmax = float(d.min().min()), float(d.max().max())
            elif isinstance(t, FreqTrack) and t.vmin is None:
                d = t.freq_data
                t.vmin, t.vmax = float(d.min().min()), float(d.max().max())

    @staticmethod
    def _pin_bar_scales(top, bottom, left, right) -> None:
        """Pin every BarTrack's value axis: one scale per ``unit`` among bars on
        the same matrix axis, otherwise each track's own scale. Warn when bars
        on one side differ in scale and nobody said whether they compare."""
        for sides in ((top, bottom), (left, right)):
            bars = [t for side in sides for t in side if isinstance(t, BarTrack)]
            by_unit: dict = {}
            for t in bars:
                t._shared_max = None
                key = id(t) if t.unit is None else t.unit
                by_unit.setdefault(key, []).append(t)
            for same_unit in by_unit.values():
                if len({t.scale for t in same_unit}) > 1:
                    raise ValueError(
                        f"BarTracks {[t.label for t in same_unit]} share "
                        f"unit={same_unit[0].unit!r} but mix linear and log axes, so "
                        "equal lengths would mean different values. Pass the same "
                        "scale= to all of them, or give them different unit= values."
                    )
                shared = max(t._axis_max() for t in same_unit)
                for t in same_unit:
                    t._shared_max = shared

            for side in sides:
                adjacent = [t for t in side if isinstance(t, BarTrack)]
                if (
                    any(t.unit is None for t in adjacent)
                    and len({t._shared_max for t in adjacent}) > 1
                ):
                    scales = ", ".join(
                        f"{t.label!r} (0-{t._shared_max:g})" for t in adjacent
                    )
                    warnings.warn(
                        f"BarTracks on the {adjacent[0].side} side use different "
                        f"scales: {scales}; equal bar lengths mean different "
                        "values. Pass the same unit= (e.g. unit='%') to tracks "
                        "that should share a scale, or different unit= values if "
                        "they are not comparable.",
                        UserWarning,
                        stacklevel=3,
                    )

    def _render_sectioned(
        self,
        fig,
        main_track,
        top,
        bottom,
        left,
        right,
        *,
        main_w,
        main_h,
        legend_width,
        legend_pad,
        wspace,
        hspace,
        show_sample_labels=True,
        show_feature_labels=True,
        reserve_left_gutter=None,
        feature_labels=None,
        sample_labels=None,
        feature_gutter_size=3.0,
        sample_gutter_size=3.0,
        group_freq=(),
    ) -> None:
        """Grouped layout: split the matrix into sections with whitespace gaps,
        rendering a sliced copy of each track per section, plus group titles.

        ``group_freq`` has one frequency track per sample section, or none."""
        fsecs = self._axis_sections("feature")
        ssecs = self._axis_sections("sample")
        gf, gs_ = len(fsecs), len(ssecs)
        fcfg, scfg = self._feature_groups, self._sample_groups
        feat_gap = fcfg["gap"] if fcfg else 0.0
        samp_gap = scfg["gap"] if scfg else 0.0
        show_ft = bool(fcfg and fcfg["show_titles"])
        show_st = bool(scfg and scfg["show_titles"])
        if reserve_left_gutter is None:
            reserve_left_gutter = bool(show_feature_labels)
        n_feat, n_samp = self.pivot_table.shape

        self._fix_shared_scales(main_track, top, bottom, left, right)

        height_ratios: list[float] = []
        fixed_rows: dict[int, float] = {}  # row -> height in points

        def add_row(h):
            height_ratios.append(h)
            return len(height_ratios) - 1

        stitle_row = add_row(1.0) if show_st else None
        top_rows = self._track_rows(height_ratios, fixed_rows, top)
        feat_rows = []
        for fi, (_lbl, pos) in enumerate(fsecs):
            feat_rows.append(add_row(main_h * len(pos) / n_feat))
            if fi < gf - 1:
                add_row(feat_gap)
        bottom_rows = self._track_rows(
            height_ratios, fixed_rows, bottom, last_is_free=not show_sample_labels
        )
        sgut_row = add_row(sample_gutter_size) if show_sample_labels else None

        def row_spans(rows: list[int]) -> list[tuple]:
            """Top and bottom of each row, in points from the top of the page."""
            ratios = self._resolve_rows(height_ratios, fixed_rows, fig)
            grid = GridSpec(
                len(ratios), 1, height_ratios=ratios, hspace=hspace, figure=fig
            )
            bottoms, tops, _, _ = grid.get_grid_positions(fig)
            page = fig.get_figheight() * 72
            return [((1 - tops[row]) * page, (1 - bottoms[row]) * page) for row in rows]

        width_ratios: list[float] = []

        def add_col(w):
            width_ratios.append(w)
            return len(width_ratios) - 1

        # Size the feature-group title column tightly around the rotated group
        # labels; gene names and horizontal track labels already live inside
        # fgut_col, so ftitle_col only needs room for the rotated title lines.
        if show_ft:
            ftitle_width_pt = self._title_ruler(fig, fcfg["title_fontsize"])

        def place_feature_titles() -> list[_PlacedTitle]:
            # Below the matrix there is free space; above it are other titles.
            sections = row_spans(feat_rows)
            limits = (
                sections[0][0],
                fig.get_figheight() * 72 - self._PAGE_EDGE_PT,
            )
            titles = [str(flbl) for flbl, _fpos in fsecs]
            return self._place_group_titles(
                titles, sections, limits, fcfg, ftitle_width_pt
            )

        if show_ft:
            other_w = (
                sum(t.size for t in left)
                + (feature_gutter_size if reserve_left_gutter else 0.0)
                + main_w
                + sum(t.size for t in group_freq)
                + samp_gap * max(gs_ - 1, 0)
                + (samp_gap if (group_freq and right) else 0.0)
                + sum(t.size for t in right)
                + (legend_pad if legend_pad > 0 else 0.0)
                + legend_width
            )
            depth = self._titles_depth_pt(place_feature_titles(), fcfg)
            ftitle_col = add_col(
                self._pts_to_width_ratio(depth + 8.0, fig, other_w, min_ratio=0.8)
            )
        else:
            ftitle_col = None
        left_cols = [add_col(t.size) for t in left]
        # feature-label / clearance gutter: between the left tracks/titles and
        # the matrix so gene names and horizontal track labels stay clear.
        fgut_col = add_col(feature_gutter_size) if reserve_left_gutter else None
        samp_cols = []
        # One narrow column right after each sample section, before its gap.
        group_freq_cols: list[int] = []
        for si, (_lbl, pos) in enumerate(ssecs):
            samp_cols.append(add_col(main_w * len(pos) / n_samp))
            if group_freq:
                group_freq_cols.append(add_col(group_freq[si].size))
            if si < gs_ - 1:
                add_col(samp_gap)
        # keep the overall freq bar (a right track) clear of the per-section strips
        if group_freq and right:
            add_col(samp_gap)
        right_cols = [add_col(t.size) for t in right]
        if legend_pad > 0:
            add_col(legend_pad)
        legend_col = add_col(legend_width)

        if show_st:
            grid = GridSpec(
                1,
                len(width_ratios),
                width_ratios=width_ratios,
                wspace=wspace,
                figure=fig,
            )
            _, _, starts, ends = grid.get_grid_positions(fig)
            page = fig.get_figwidth() * 72
            spans = [(starts[col] * page, ends[col] * page) for col in samp_cols]
            [(row_start, row_end), (matrix_start, _)] = row_spans(
                [stitle_row, feat_rows[0]]
            )
            bar_labels = [(top[0], sum(spans[0]) / 2, 0.0)] if top else []
            bar_labels += [
                (t, (starts[col] + ends[col]) / 2 * page, matrix_start - row_end)
                for col, t in [
                    *zip(left_cols, left),
                    *zip(group_freq_cols, group_freq),
                    *zip(right_cols, right),
                ]
            ]
            stitles = self._place_sample_titles(
                ssecs,
                spans,
                [entry for entry in bar_labels if self._bar_label_pt(entry[0])],
            )
            # One line may use the top margin. A higher stack must leave room
            # there for a figure title of two lines, so its row grows if needed.
            depth = self._titles_depth_pt(stitles, scfg)
            if depth > self._LINE_HEIGHT * scfg["title_fontsize"]:
                figure_title_pt = self._figure_title_pt(fig)
                if depth > row_end - figure_title_pt:
                    fixed_rows[stitle_row] = depth + figure_title_pt - row_start

        height_ratios = self._resolve_rows(height_ratios, fixed_rows, fig)
        self.gs = GridSpec(
            len(height_ratios),
            len(width_ratios),
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            figure=fig,
        )

        # main matrix sub-axes (gf x gs)
        self._matrix_axes = []
        for fi, (_flbl, fpos) in enumerate(fsecs):
            for si, (_slbl, spos) in enumerate(ssecs):
                ax = fig.add_subplot(self.gs[feat_rows[fi], samp_cols[si]])
                # gene names are drawn in the feature gutter, not the matrix
                sub = main_track.subset(feat=fpos, samp=spos)
                sub.render(ax)
                self._matrix_axes.append(ax)
                ax.set_xticks([])  # sample names live in the bottom gutter
        self.ax_heatmap = self._matrix_axes[0]

        # top / bottom tracks (sample sections)
        for ti, t in enumerate(top):
            for si, (_slbl, spos) in enumerate(ssecs):
                ax = fig.add_subplot(self.gs[top_rows[ti], samp_cols[si]])
                # render owns the value-axis limits (incl. BarTrack grow/shared
                # scale); only the first section keeps the value axis + label.
                sub = t.subset(samp=spos)
                if isinstance(sub, BarTrack):
                    sub.show_label = si == 0
                sub.render(ax)
                if si > 0:
                    ax.set_ylabel("")
                    ax.set_yticks([])
                    ax.spines["left"].set_visible(False)
        for ti, t in enumerate(bottom):
            for si, (_slbl, spos) in enumerate(ssecs):
                ax = fig.add_subplot(self.gs[bottom_rows[ti], samp_cols[si]])
                sub = t.subset(samp=spos)
                if isinstance(sub, BarTrack):
                    sub.show_label = si == 0
                sub.render(ax)
                if si > 0:
                    ax.set_yticks([])
                    ax.set_ylabel("")
                    ax.spines["left"].set_visible(False)
                ax.set_xticks([])  # sample names live in the bottom gutter

        # left / right tracks and the frequency of each sample group (feature
        # sections): label above the first section, value axis below the last one.
        for col, t in [
            *zip(left_cols, left),
            *zip(right_cols, right),
            *zip(group_freq_cols, group_freq),
        ]:
            for fi, (_flbl, fpos) in enumerate(fsecs):
                ax = fig.add_subplot(self.gs[feat_rows[fi], col])
                sub = t.subset(feat=fpos)
                if isinstance(sub, BarTrack):
                    sub.show_label = fi == 0
                sub.render(ax)
                if fi < gf - 1:
                    ax.set_xticks([])
                    ax.spines["bottom"].set_visible(False)

        # label gutters: one per section, labels sliced to the section
        if show_feature_labels and fgut_col is not None:
            for fi, (_flbl, fpos) in enumerate(fsecs):
                ax = fig.add_subplot(self.gs[feat_rows[fi], fgut_col])
                self._draw_label_gutter(
                    ax, [feature_labels[i] for i in fpos], axis="y", n=len(fpos)
                )
        if sgut_row is not None:
            for si, (_slbl, spos) in enumerate(ssecs):
                ax = fig.add_subplot(self.gs[sgut_row, samp_cols[si]])
                self._draw_label_gutter(
                    ax, [sample_labels[i] for i in spos], axis="x", n=len(spos)
                )
                self._sample_gutter_axes.append(ax)

        # group titles
        if show_st:
            x, ha = {
                "start": (0.0, "left"),
                "center": (0.5, "center"),
                "end": (1.0, "right"),
            }[scfg["title_align"]]
            for col, title in zip(samp_cols, stitles):
                ax = fig.add_subplot(self.gs[stitle_row, col])
                ax.axis("off")
                ax.text(
                    x,
                    0.0,
                    title.text,
                    transform=offset_copy(
                        ax.transData, fig, x=title.shift, y=title.depth, units="points"
                    ),
                    ha=ha,
                    va="bottom",
                    fontsize=scfg["title_fontsize"],
                    fontweight="bold",
                )
        if show_ft:
            y, va, line_alignment = {
                "start": (1.0, "top", "right"),
                "center": (0.5, "center", "center"),
                "end": (0.0, "bottom", "left"),
            }[fcfg["title_align"]]
            for row, title in zip(feat_rows, place_feature_titles()):
                ax = fig.add_subplot(self.gs[row, ftitle_col])
                ax.axis("off")
                ax.text(
                    0.85,
                    y,
                    title.text,
                    transform=offset_copy(
                        ax.transData,
                        fig,
                        x=-title.depth,
                        y=-title.shift,
                        units="points",
                    ),
                    rotation=90,
                    ha="right",
                    va=va,
                    multialignment=line_alignment,
                    fontsize=fcfg["title_fontsize"],
                    fontweight="bold",
                )

        # legend spans the matrix rows
        self.ax_legend = fig.add_subplot(
            self.gs[feat_rows[0] : feat_rows[-1] + 1, legend_col]
        )

    def plot_bar(
        self,
        fontsize: int = 6,
        bar_value: bool = False,
        bar_col: str = "mutations_count",
        ylabel_size: int = 8,
    ) -> OncoPlot:
        """
        Plot a sample-metadata bar chart (mutation count by default).

        Legacy shorthand for the canonical ``add_bar()``; prefer ``add_bar()``
        in new code.

        Parameters
        ----------
        fontsize : int, default 6
            Font size for bar value annotations
        bar_value : bool, default False
            Whether to show values on top of bars
        bar_col : str, default "mutations_count"
            Column name in sample_metadata to use for bar values
        ylabel_size : int, default 8
            Font size for y-axis label

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        if bar_col == "TMB" and bar_col not in self.sample_metadata.columns:
            raise ValueError(
                f"Column '{bar_col}' not found in sample metadata. Attach audited "
                "TMB from MAF.calculate_tmb_audit().summary first."
            )
        if bar_col not in self.sample_metadata.columns:
            raise ValueError(f"Column '{bar_col}' not found in sample metadata.")

        self.tracks.append(
            BarTrack(
                self.sample_metadata[bar_col].values,
                bar_col,
                bar_value=bar_value,
                fontsize=fontsize,
                ylabel_size=ylabel_size,
            )
        )
        return self

    def plot_freq(
        self,
        freq_columns: list[str] | None = None,
        annot_fontsize: int = 8,
        linewidths: float = 1,
        xtick_fontsize: int = 9,
    ) -> OncoPlot:
        """
        Plot frequency heatmap showing mutation frequencies for each gene.

        Legacy shorthand for the canonical ``add_freq()``; prefer ``add_freq()``
        in new code.

        Parameters
        ----------
        freq_columns : list, default ["freq"]
            List of frequency columns to display
        annot_fontsize : int, default 8
            Font size for annotations
        linewidths: float, default 1
            Width of lines between cells
        xtick_fontsize
            Font size for x-axis tick labels (defaults 9)

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        freq_columns = ["freq"] if freq_columns is None else list(freq_columns)
        self._require_columns(
            self.feature_metadata, freq_columns, "feature_metadata", self._FREQ_HINT
        )
        self.tracks.append(
            FreqTrack(
                self.feature_metadata[freq_columns],
                line_color=self.line_color,
                annot_fontsize=annot_fontsize,
                linewidths=linewidths,
                xtick_fontsize=xtick_fontsize,
            )
        )
        return self

    def plot_categorical_metadata(
        self,
        annotate: bool = False,
        cmap_dict: dict | None = None,
        alpha: float = 1.0,
        default_cmap: str = "pastel",
        annotation_font_size: int = 10,
        annotate_text_color: str = "black",
        linewidths: float = 1,
    ) -> OncoPlot:
        """
        Plot categorical metadata as color-coded heatmaps below the main mutation heatmap.

        Parameters
        ----------
        annotate : bool, default False
            Whether to display category labels on the heatmap
        cmap_dict : dict, optional
            Dictionary mapping columns to ``{category: color}`` mappings, e.g.::

                {
                    "subtype": {"LUAD": "orange", "LUSC": "blue", "ASC": "green"},
                    "smoke": {"is_smoke": "gray", "no_smoke": "white"},
                }
        alpha : float, default 1.0
            Transparency level (0-1)
        default_cmap : str, default "pastel"
            Default color palette for categories without specified colors
        annotation_font_size : int, default 10
            Font size for annotations
        annotate_text_color : str, default "black"
            Color of annotation text
        linewidths : float, default 0.1
            Width of lines between cells

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        for col in self.categorical_columns:
            data = self.sample_metadata[[col]].T  # Ensure you pass a DataFrame

            # Use ColorManager to generate color mapping
            column_cmap = cmap_dict.get(col, {}) if cmap_dict else {}
            if not column_cmap:
                column_cmap = self.color_manager.generate_categorical_cmap(
                    data.iloc[0], default_palette=default_cmap
                )

            self.tracks.append(
                CategoricalTrack(
                    data,
                    column_cmap,
                    col,
                    side="bottom",
                    line_color=self.line_color,
                    linewidths=linewidths,
                    alpha=alpha,
                    annotate=annotate,
                    annotation_font_size=annotation_font_size,
                    annotate_text_color=annotate_text_color,
                    ytick_fontsize=self.ytick_fontsize,
                )
            )

        return self

    def add_xticklabel(
        self, fontsize: int | None = None, rotation: float = 90
    ) -> OncoPlot:
        """Legacy: restyle the auto-drawn sample-name gutter labels.

        Sample names are now rendered in a dedicated bottom gutter block by
        ``render()`` (pass ``sample_labels=`` to override them, or
        ``show_sample_labels=`` to force on/off). This shim is kept for
        backward compatibility: it re-applies ``rotation`` / ``fontsize`` to the
        already-drawn gutter labels. Call it after ``render()``.

        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        for ax in getattr(self, "_sample_gutter_axes", []):
            for label in ax.texts:  # gutter labels are ax.text artists
                label.set_rotation(rotation)
                if fontsize is not None:
                    label.set_fontsize(fontsize)
        return self

    def numeric_heatmap(
        self,
        cmap: str = "Blues",
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric: bool = False,
        yticklabels: bool = True,
        annot: bool = False,
        fmt: str = ".2f",
        ytick_fontsize: int | None = None,
        linewidths: float = 1,
        show_ylabel: bool = False,
    ) -> OncoPlot:
        """
        Plot numeric heatmap with customizable y-axis tick label font size.

        Legacy shorthand for the canonical ``main(kind="cnv")``; prefer
        ``main(kind="cnv")`` in new code.

        Parameters
        ----------
        cmap : str, default "Blues"
            Colormap for the heatmap
        vmin : float, optional
            Minimum value for color scale
        vmax : float, optional
            Maximum value for color scale
        symmetric : bool, default False
            Whether to use symmetric color scale
        yticklabels : bool, default True
            Whether to show y-axis labels (gene names)
        annot : bool, default False
            Whether to annotate cells with values
        fmt : str, default ".2f"
            Format string for annotations
        ytick_fontsize : int, optional
            Font size for y-axis tick labels (defaults to self.ytick_fontsize)
        linewidths : int, default 1
            Width of lines between cells
        show_ylabel : bool, default False
        Returns
        -------
        self : OncoPlot
            Returns self for method chaining
        """
        if ytick_fontsize is None:
            ytick_fontsize = self.ytick_fontsize

        # Register-only convenience over main(kind="cnv"); drawn on render(),
        # where the NumericMatrixTrack renders its own inset colorbar.
        self.tracks.append(
            NumericMatrixTrack(
                self.pivot_table,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                symmetric=symmetric,
                yticklabels=yticklabels,
                annot=annot,
                fmt=fmt,
                ytick_fontsize=ytick_fontsize,
                linewidths=linewidths,
                show_ylabel=show_ylabel,
            )
        )
        return self

    @staticmethod
    def default_oncoplot(
        pivot_table: "PivotTable",
        figsize: tuple[int, int] = (30, 15),
    ) -> OncoPlot:
        """
        Create a default oncoplot with standard components.

        Convenience constructor that registers the main mutation heatmap, the
        frequency column and a raw mutation-count bar, then renders.

        Parameters
        ----------
        pivot_table : PivotTable
            The PivotTable instance containing mutation data
        figsize : tuple, default (30, 15)
            Figure size (width, height)

        Returns
        -------
        oncoplot : OncoPlot
            Configured and rendered OncoPlot instance
        """
        table = pivot_table.copy()
        if "mutations_count" not in table.sample_metadata.columns:
            table.sample_metadata["mutations_count"] = (
                table.to_binary_table().sum(axis=0).astype(int)
            )
        return (
            OncoPlot(pivot_table=table, figsize=figsize)
            .main()
            .add_bar("mutations_count", side="top")
            .add_freq(side="right")
            .render()
            .add_xticklabel()
        )
