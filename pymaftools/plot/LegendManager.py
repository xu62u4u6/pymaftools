from __future__ import annotations

import warnings
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from typing import Any, Literal, NamedTuple
import matplotlib.axes as Axes


def _swatch_kwargs(
    color: Any, *, default_edgecolor: str = "none", default_linewidth: float = 0
) -> dict[str, Any]:
    """Build Rectangle patch kwargs from a colour or hatched swatch style dict."""
    if isinstance(color, dict):
        return {
            "facecolor": color["facecolor"],
            "edgecolor": color.get("edgecolor", default_edgecolor),
            "hatch": color.get("hatch"),
            "linewidth": color.get("linewidth", default_linewidth),
        }
    return {
        "facecolor": color,
        "edgecolor": default_edgecolor,
        "linewidth": default_linewidth,
    }


class _LegendBlock(NamedTuple):
    """A legend title with the entries that must stay below it."""

    title: str
    items: list[tuple[str, Any]]
    colorbar: dict[str, Any] | None
    height: float  # axes fraction, with the gap to the next legend


class LegendManager:
    """
    Specialized class for legend management.

    Responsible for managing and plotting various types of legends, including
    mutation types, categorical variables, numeric variables, etc.
    Supports advanced features for PCA plots including shape markers, numeric
    colorbars, and mixed legends.
    """

    def __init__(self, ax: Axes.Axes | None = None):
        """
        Initialize legend manager.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Matplotlib axis object; if None, axis must be provided when plotting.
        """
        self.ax = ax
        self.legend_dict: dict[str, dict[str, str]] = {}
        self.shape_dict: dict[str, dict[str, str]] = {}  # For shape legends
        self.numeric_legends: dict[str, dict[str, Any]] = {}  # For numeric colorbars
        # Space taken by the last plot_legends() call, in nominal column widths.
        self.drawn_width = 1.0

    def set_axis(self, ax: Axes.Axes) -> LegendManager:
        """
        Set the axis for legend plotting.

        Parameters
        ----------
        ax : Axes.Axes
            matplotlib axis object.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        self.ax = ax
        return self

    def add_legend(self, legend_name: str, color_dict: dict[str, str]) -> LegendManager:
        """
        Add legend information.

        Parameters
        ----------
        legend_name : str
            Legend name, such as 'Mutation', 'Subtype', 'Sex', etc.
        color_dict : dict[str, str]
            Color mapping dictionary, such as ``{'M': 'blue', 'F': 'red'}``.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        self.legend_dict[legend_name] = color_dict
        return self

    def remove_legend(self, legend_name: str) -> LegendManager:
        """
        Remove a specified legend.

        Parameters
        ----------
        legend_name : str
            Name of the legend to remove.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        if legend_name in self.legend_dict:
            del self.legend_dict[legend_name]
        return self

    def clear_legends(self) -> LegendManager:
        """
        Clear all legends.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        self.legend_dict.clear()
        self.numeric_legends.clear()
        self.shape_dict.clear()
        return self

    def get_legend_dict(self) -> dict[str, dict[str, str]]:
        """
        Get the current legend dictionary.

        Returns
        -------
        dict[str, dict[str, str]]
            Complete legend dictionary.
        """
        return self.legend_dict.copy()

    def plot_legends(
        self,
        ax: Axes.Axes | None = None,
        fontsize: int = 8,
        title_fontsize: int = 10,
        legend_spacing: float = 0.08,
        item_spacing: float = 0.02,
        start_y: float = 0.95,
        rect_width: float = 0.06,
        rect_height: float = 0.02,
        text_offset_x: float = 0.14,
        title_offset_y: float = 0.05,
        item_offset_y: float = 0.035,
        legend_gap: float = 0.03,
        colorbar_width: float = 0.55,
        colorbar_height: float = 0.022,
        ncols: int | Literal["auto"] = 1,
        column_width: float | None = None,
    ) -> LegendManager:
        """
        Plot all legends.

        Parameters
        ----------
        ax : Axes.Axes, optional
            matplotlib axis object, use initialization axis if None.
        fontsize : int
            Legend item font size.
        title_fontsize : int
            Legend title font size.
        legend_spacing : float
            Spacing between different legends.
        item_spacing : float
            Spacing between items within the same legend.
        start_y : float
            Starting Y position.
        rect_width : float
            Color rectangle width (fraction of a column).
        rect_height : float
            Color rectangle height.
        text_offset_x : float
            X position of the item text (fraction of a column).
        title_offset_y : float
            Y offset after title.
        item_offset_y : float
            Y offset between items.
        legend_gap : float
            Gap between legends.
        ncols : int or "auto", default 1
            Number of columns, filled top to bottom and then left to right.
            ``"auto"`` opens a new column when the current one is full; a legend
            longer than a whole column continues in the next one under the
            title ``"<name> (cont.)"``. A number spreads whole legends over at
            most that many columns of similar height.
        column_width : float, optional
            Nominal width of a column (axes fraction). By default the columns
            share the axis equally. A column whose text is longer gets wider,
            so neighbouring columns never overlap.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        # Determine which axis to use
        target_ax = ax if ax is not None else self.ax
        if target_ax is None:
            raise ValueError(
                "No axis provided. Please set axis using set_axis() or provide ax parameter."
            )
        is_count = isinstance(ncols, Integral) and not isinstance(ncols, bool)
        if ncols != "auto" and not (is_count and ncols >= 1):
            raise ValueError(
                f"The number of legend columns must be 1, 2, ... or 'auto'; got "
                f'{ncols!r}. Try render(legend_ncols="auto") on an OncoPlot, or '
                'plot_legends(ncols="auto").'
            )

        self.drawn_width = 1.0
        # Return if there is nothing to draw
        if not self.legend_dict and not self.numeric_legends:
            return self

        # Clear axis and set basic properties
        target_ax.clear()
        target_ax.axis("off")
        target_ax.set_ylim(0, 1)

        # Spacing arguments are axes fractions, but glyphs are sized in points:
        # on a short legend axis a fixed fraction shrinks below the text height
        # and the title collides with the first item (issue #17). Floor each
        # vertical step at the physical size its text needs; tall axes keep the
        # caller's fractions unchanged.
        title_offset_y, item_offset_y = self._physical_spacing_floor(
            target_ax,
            fontsize=fontsize,
            title_fontsize=title_fontsize,
            rect_height=rect_height,
            title_offset_y=title_offset_y,
            item_offset_y=item_offset_y,
        )

        # Swatch legends first, then continuous colorbars (numeric legends).
        blocks = [
            _LegendBlock(
                name,
                list(color_dict.items()),
                None,
                title_offset_y + len(color_dict) * item_offset_y + legend_gap,
            )
            for name, color_dict in self.legend_dict.items()
        ] + [
            _LegendBlock(
                info["label"],
                [],
                info,
                title_offset_y + colorbar_height + item_offset_y + legend_gap,
            )
            for info in self.numeric_legends.values()
        ]
        columns = [blocks]
        if ncols == "auto":
            room_for_items = start_y - title_offset_y - legend_gap
            items_per_column = max(1, int(room_for_items / item_offset_y + 1e-9))
            blocks = self._split_long_legends(blocks, items_per_column, item_offset_y)
        if ncols != 1:
            columns = self._arrange_columns(blocks, ncols, start_y)
        # One x unit is one nominal column, whatever the number of columns.
        shared_equally = column_width is None or len(columns) == 1
        target_ax.set_xlim(0, len(columns) if shared_equally else 1 / column_width)

        def draw_block(
            block: _LegendBlock, x_offset: float, y_position: float
        ) -> float:
            """Draw one legend from ``y_position`` down; return where the next starts."""
            target_ax.text(
                x_offset + 0.05,
                y_position,
                block.title,
                fontsize=title_fontsize,
                fontweight="bold",
                va="top",
                ha="left",
            )
            y_position -= title_offset_y

            for label, color in block.items:
                rect = Rectangle(
                    (x_offset + 0.05, y_position - rect_height / 2),
                    rect_width,
                    rect_height,
                    **_swatch_kwargs(color),
                )
                rect.set_clip_on(False)  # label text is never clipped either
                target_ax.add_patch(rect)
                target_ax.text(
                    x_offset + text_offset_x,
                    y_position,
                    label,
                    fontsize=fontsize,
                    va="center",
                    ha="left",
                )
                y_position -= item_offset_y

            if block.colorbar is not None:
                info = block.colorbar
                cax = target_ax.inset_axes(
                    [
                        x_offset + 0.05,
                        y_position - colorbar_height,
                        colorbar_width,
                        colorbar_height,
                    ],
                    transform=target_ax.transData,
                )
                sm = ScalarMappable(
                    norm=Normalize(vmin=info["vmin"], vmax=info["vmax"]),
                    cmap=info["colormap"],
                )
                cbar = target_ax.figure.colorbar(sm, cax=cax, orientation="horizontal")
                cbar.set_ticks([info["vmin"], info["vmax"]])
                cbar.set_ticklabels([f"{info['vmin']:.3g}", f"{info['vmax']:.3g}"])
                cbar.ax.tick_params(labelsize=fontsize, length=2, width=0.5, pad=1)
                cbar.outline.set_linewidth(0)
                # leave room for the colorbar and its tick labels below
                y_position -= colorbar_height + item_offset_y
            return y_position - legend_gap

        lowest_y = start_y
        column_start = 0.0
        for column in columns:
            n_texts, n_colorbars = len(target_ax.texts), len(target_ax.child_axes)
            y_position = start_y
            for block in column:
                y_position = draw_block(block, column_start, y_position)
            lowest_y = min(lowest_y, y_position)

            if len(columns) > 1:
                drawn = [
                    *(text.get_window_extent() for text in target_ax.texts[n_texts:]),
                    *(
                        cax.get_tightbbox()
                        for cax in target_ax.child_axes[n_colorbars:]
                    ),
                ]
                (origin, _), (unit, _) = target_ax.transData.transform([(0, 0), (1, 0)])
                pixels_per_unit = unit - origin
                text_end = (max(box.x1 for box in drawn) - origin) / pixels_per_unit
                gap = self._COLUMN_GAP_PT / 72 * target_ax.figure.dpi / pixels_per_unit
                self.drawn_width = max(column_start + 1, text_end)
                column_start = max(column_start + 1, text_end + gap)

        if lowest_y < -1e-9:
            more_columns = (
                ""
                if ncols == "auto"
                else 'pass legend_ncols="auto" to continue in more columns '
                '(plot_legends: ncols="auto"), '
            )
            warnings.warn(
                "Legend content does not fit in the legend axis and is clipped "
                f"at the bottom; {more_columns}enlarge the figure height or reduce "
                "the number of legend entries / font sizes.",
                UserWarning,
                stacklevel=2,
            )
        return self

    # Clear space between the longest text of a column and the next column.
    _COLUMN_GAP_PT = 10

    @staticmethod
    def _split_long_legends(
        blocks: list[_LegendBlock], items_per_column: int, item_offset_y: float
    ) -> list[_LegendBlock]:
        """Cut legends that no single column can hold into column-sized parts."""
        parts = []
        for block in blocks:
            n_items = len(block.items)
            for first in range(0, max(n_items, 1), items_per_column):
                items = block.items[first : first + items_per_column]
                parts.append(
                    block._replace(
                        title=block.title if first == 0 else f"{block.title} (cont.)",
                        items=items,
                        height=block.height - (n_items - len(items)) * item_offset_y,
                    )
                )
        return parts

    @staticmethod
    def _arrange_columns(
        blocks: list[_LegendBlock], ncols: int | Literal["auto"], column_height: float
    ) -> list[list[_LegendBlock]]:
        """Assign legends to columns in reading order.

        ``"auto"`` fills each column up to ``column_height``. A number uses the
        lowest height that needs no more than ``ncols`` columns.
        """

        def fill(limit: float) -> list[list[_LegendBlock]]:
            columns: list[list[_LegendBlock]] = [[]]
            used = 0.0
            for block in blocks:
                if columns[-1] and used + block.height > limit + 1e-9:
                    columns.append([])
                    used = 0.0
                columns[-1].append(block)
                used += block.height
            return columns

        if ncols == "auto":
            return fill(column_height)
        ends = np.cumsum([0.0, *(block.height for block in blocks)])
        tallest = max(block.height for block in blocks)
        limits = sorted(
            height
            for first, start in enumerate(ends)
            for height in ends[first + 1 :] - start
            if height >= tallest - 1e-9
        )
        return next(columns for columns in map(fill, limits) if len(columns) <= ncols)

    @staticmethod
    def _physical_spacing_floor(
        ax: Axes.Axes,
        *,
        fontsize: float,
        title_fontsize: float,
        rect_height: float,
        title_offset_y: float,
        item_offset_y: float,
    ) -> tuple[float, float]:
        """Raise vertical steps (axes fractions) to the minimum their text needs.

        ``title_offset_y`` separates a top-aligned title from the first item's
        centre line, so it must clear the title glyph height plus half of the
        item (text or swatch, whichever is taller). ``item_offset_y`` separates
        two centre-aligned items. Sizes in points are converted to the axis'
        current physical height; returns the inputs unchanged when the axis is
        tall enough (or its height is unknown).
        """
        axis_height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
        if axis_height_pt <= 0:
            return title_offset_y, item_offset_y
        pad_pt = 2.0
        line_factor = 1.25  # glyph box incl. ascender/descender, per point
        swatch_height_pt = rect_height * axis_height_pt
        item_height_pt = max(fontsize * line_factor, swatch_height_pt)
        min_title_step_pt = title_fontsize * line_factor + item_height_pt / 2 + pad_pt
        min_item_step_pt = item_height_pt + pad_pt
        return (
            max(title_offset_y, min_title_step_pt / axis_height_pt),
            max(item_offset_y, min_item_step_pt / axis_height_pt),
        )

    def plot_horizontal_legend(
        self,
        ax: Axes.Axes | None = None,
        fontsize: int = 8,
        title_fontsize: int = 10,
        columns: int = 3,
        rect_size: tuple[float, float] = (0.03, 0.03),
        spacing: tuple[float, float] = (0.15, 0.1),
    ) -> LegendManager:
        """
        Plot legends in horizontal layout.

        Parameters
        ----------
        ax : Axes.Axes, optional
            matplotlib axis object.
        fontsize : int
            Item font size.
        title_fontsize : int
            Title font size.
        columns : int
            Number of items per row.
        rect_size : Tuple[float, float]
            Color rectangle size (width, height).
        spacing : Tuple[float, float]
            Item spacing (horizontal spacing, vertical spacing).

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        target_ax = ax if ax is not None else self.ax
        if target_ax is None:
            raise ValueError("No axis provided.")

        if not self.legend_dict:
            return self

        target_ax.clear()
        target_ax.axis("off")
        target_ax.set_xlim(0, 1)
        target_ax.set_ylim(0, 1)

        y_position = 0.9

        for legend_name, color_dict in self.legend_dict.items():
            # Plot title
            target_ax.text(
                0.05,
                y_position,
                legend_name,
                fontsize=title_fontsize,
                fontweight="bold",
                va="top",
                ha="left",
            )
            y_position -= 0.08

            # Arrange items horizontally
            items = list(color_dict.items())
            rows = len(items) // columns + (1 if len(items) % columns else 0)

            for row in range(rows):
                x_position = 0.05
                for col in range(columns):
                    idx = row * columns + col
                    if idx >= len(items):
                        break

                    label, color = items[idx]

                    # Plot color rectangle
                    rect = Rectangle(
                        (x_position, y_position - rect_size[1] / 2),
                        rect_size[0],
                        rect_size[1],
                        **_swatch_kwargs(color),
                    )
                    rect.set_clip_on(False)  # label text is never clipped either
                    target_ax.add_patch(rect)

                    # Plot label
                    target_ax.text(
                        x_position + rect_size[0] + 0.01,
                        y_position,
                        label,
                        fontsize=fontsize,
                        va="center",
                        ha="left",
                    )

                    x_position += spacing[0]

                y_position -= spacing[1]

            y_position -= 0.05  # Space between legends

        return self

    def get_legend_info(self, legend_name: str) -> dict[str, str] | None:
        """
        Get color mapping for the specified legend.

        Parameters
        ----------
        legend_name : str
            Legend name.

        Returns
        -------
        dict[str, str] or None
            Color mapping dictionary, None if not found.
        """
        return self.legend_dict.get(legend_name)

    def has_legend(self, legend_name: str) -> bool:
        """
        Check if a legend with the specified name exists.

        Parameters
        ----------
        legend_name : str
            Legend name.

        Returns
        -------
        bool
            Whether the legend exists.
        """
        return legend_name in self.legend_dict

    def get_legend_names(self) -> list[str]:
        """
        Get all legend names.

        Returns
        -------
        list[str]
            List of legend names.
        """
        return list(self.legend_dict.keys())

    def count_legends(self) -> int:
        """
        Get the number of legends.

        Returns
        -------
        int
            Number of legends.
        """
        return len(self.legend_dict)

    def update_legend_colors(
        self, legend_name: str, color_updates: dict[str, str]
    ) -> LegendManager:
        """
        Update colors for the specified legend.

        Parameters
        ----------
        legend_name : str
            Legend name.
        color_updates : dict[str, str]
            Color mapping to update.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        if legend_name in self.legend_dict:
            self.legend_dict[legend_name].update(color_updates)
        return self

    @staticmethod
    def create_from_dict(
        legend_dict: dict[str, dict[str, str]], ax: Axes.Axes | None = None
    ) -> LegendManager:
        """
        Create legend manager from dictionary.

        Parameters
        ----------
        legend_dict : dict[str, dict[str, str]]
            Complete legend dictionary.
        ax : matplotlib.axes.Axes, optional
            Matplotlib axis object.

        Returns
        -------
        LegendManager
            New legend manager instance.
        """
        manager = LegendManager(ax)
        manager.legend_dict = legend_dict.copy()
        return manager

    def add_shape_legend(
        self, legend_name: str, shape_dict: dict[str, str]
    ) -> LegendManager:
        """
        Add shape legend information.

        Parameters
        ----------
        legend_name : str
            Legend name, such as 'Sex', 'Stage', etc.
        shape_dict : dict[str, str]
            Shape mapping dictionary, such as ``{'M': 'o', 'F': 's'}``.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        self.shape_dict[legend_name] = shape_dict
        return self

    def add_numeric_legend(
        self,
        legend_name: str,
        colormap: str,
        vmin: float,
        vmax: float,
        label: str | None = None,
    ) -> LegendManager:
        """
        Add numeric colorbar legend.

        Parameters
        ----------
        legend_name : str
            Legend name.
        colormap : str
            Colormap name (e.g., 'viridis', 'plasma').
        vmin : float
            Minimum value for colormap.
        vmax : float
            Maximum value for colormap.
        label : str, optional
            Colorbar label (default to legend_name).

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        self.numeric_legends[legend_name] = {
            "colormap": colormap,
            "vmin": vmin,
            "vmax": vmax,
            "label": label or legend_name,
        }
        return self

    def add_numeric_colorbar(
        self,
        legend_name: str,
        scatter_obj: Any,
        target_ax: Axes.Axes,
        label: str | None = None,
        orientation: str = "vertical",
        fraction: float = 0.08,
        pad: float = 0.02,
    ) -> LegendManager:
        """
        Add numeric colorbar directly to the target axis with custom format.

        Parameters
        ----------
        legend_name : str
            Legend name.
        scatter_obj : Any
            The scatter plot object for colorbar.
        target_ax : Axes.Axes
            Target axis to add colorbar to.
        label : str, optional
            Colorbar label (default to legend_name).
        orientation : str
            Colorbar orientation ('vertical' or 'horizontal').
        fraction : float
            Size of colorbar relative to parent axis.
        pad : float
            Padding between colorbar and parent axis.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        # Get the figure from the target axis
        fig = target_ax.figure

        # Create colorbar with custom format
        cbar = fig.colorbar(
            scatter_obj,
            ax=target_ax,
            orientation=orientation,
            fraction=fraction,
            pad=pad,
        )
        cbar.set_label(label or legend_name)
        cbar.outline.set_linewidth(0)

        return self

    def plot_pca_legends(
        self,
        ax: Axes.Axes | None = None,
        color_legend: str | None = None,
        shape_legend: str | None = None,
        numeric_legend: str | None = None,
        fontsize: int = 12,
        title_fontsize: int = 12,
        legend_item_spacing: float = 0.04,
        legend_group_spacing: float = 0.06,
    ) -> LegendManager:
        """
        Plot PCA-style legends with support for color, shape, and numeric legends.

        Parameters
        ----------
        ax : Axes.Axes, optional
            matplotlib axis object.
        color_legend : str, optional
            Name of categorical color legend to display.
        shape_legend : str, optional
            Name of shape legend to display.
        numeric_legend : str, optional
            Name of numeric colorbar legend to display.
        fontsize : int
            Font size for legend items.
        title_fontsize : int
            Font size for legend titles.
        legend_item_spacing : float
            Vertical spacing between items within the same legend group.
        legend_group_spacing : float
            Vertical spacing between different legend groups.

        Returns
        -------
        LegendManager
            Support method chaining.
        """
        target_ax = ax if ax is not None else self.ax
        if target_ax is None:
            raise ValueError(
                "No axis provided. Please set axis using set_axis() or provide ax parameter."
            )

        target_ax.clear()
        target_ax.axis("off")
        target_ax.set_xlim(0, 1)
        target_ax.set_ylim(0, 1)

        y_position = 0.95

        # Plot numeric colorbar if specified
        if numeric_legend and numeric_legend in self.numeric_legends:
            info = self.numeric_legends[numeric_legend]

            # Create colorbar
            cmap = colormaps.get_cmap(info["colormap"])
            norm = Normalize(vmin=info["vmin"], vmax=info["vmax"])
            sm = ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])

            # Add colorbar to the axis
            cbar_ax = target_ax.inset_axes([0.1, y_position - 0.15, 0.8, 0.03])
            cbar = plt.colorbar(sm, cax=cbar_ax, orientation="horizontal")
            cbar.set_label(info["label"], fontsize=fontsize)
            cbar.ax.tick_params(labelsize=fontsize - 2)

            y_position -= 0.25

        # Plot categorical color legend if specified
        if color_legend and color_legend in self.legend_dict:
            target_ax.text(
                0.05,
                y_position,
                color_legend,
                fontsize=title_fontsize,
                fontweight="bold",
                transform=target_ax.transAxes,
            )
            y_position -= 0.05

            color_dict = self.legend_dict[color_legend]
            for label, color in color_dict.items():
                # Color rectangle
                rect = Rectangle(
                    (0.05, y_position - 0.015),
                    0.06,
                    0.025,
                    transform=target_ax.transAxes,
                    **_swatch_kwargs(color),
                )
                rect.set_clip_on(False)  # label text is never clipped either
                target_ax.add_patch(rect)
                # Color label
                target_ax.text(
                    0.15,
                    y_position,
                    str(label),
                    fontsize=fontsize - 1,
                    va="center",
                    transform=target_ax.transAxes,
                )
                y_position -= legend_item_spacing

            y_position -= legend_group_spacing

        # Plot shape legend if specified
        if shape_legend and shape_legend in self.shape_dict:
            target_ax.text(
                0.05,
                y_position,
                shape_legend,
                fontsize=title_fontsize,
                fontweight="bold",
                transform=target_ax.transAxes,
            )
            y_position -= 0.05

            shape_dict = self.shape_dict[shape_legend]
            for label, marker in shape_dict.items():
                # Shape marker
                target_ax.scatter(
                    [0.08],
                    [y_position],
                    marker=marker,  # type: ignore
                    c="black",
                    s=40,
                    transform=target_ax.transAxes,
                )
                # Shape label
                target_ax.text(
                    0.15,
                    y_position,
                    str(label),
                    fontsize=fontsize - 1,
                    va="center",
                    transform=target_ax.transAxes,
                )
                y_position -= legend_item_spacing

        return self
