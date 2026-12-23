from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from typing import Any
from matplotlib.colors import to_rgb, to_hex
import colorsys

from ..core.variant_groups import FUNCTIONAL_GROUP, FUNCTIONAL_ORDER


class ColorManager:
    """
    Unified color mapping and palette management for OncoPlot visualizations.

    This class provides centralized management of color schemes, including
    predefined color maps for different mutation types, CNV data, and utilities
    for generating categorical color mappings.
    """

    # Predefined colormaps
    NONSYNONYMOUS_CMAP = {
        "False": "#FFFFFF",
        "Missense_Mutation": "gray",
        "Frame_Shift_Ins": "#FF4500",  # Dark red
        "Frame_Shift_Del": "#3E85C0",  # Dark blue
        "In_Frame_Ins": "#E8656E",  # Light red
        "In_Frame_Del": "#ADDBEA",  # Light blue
        "Nonsense_Mutation": "#98E28F",  # Low-saturation green
        "Splice_Site": "#D0875D",  # Low-saturation brown
        "Translation_Start_Site": "#9467BD",  # Purple
        "Nonstop_Mutation": "#E5C14B",  # Amber
        "Multi_Hit": "#222222",  # Black (multiple mutations)
        "Unknown": "#117A65",  # Dark teal (mutated, class missing)
    }

    NOT_ASSESSED_COLOR = "#F4F4F4"
    """Pale fill for gene-sample cells an ObservationMask marks unobserved
    (not sequenced), paired with diagonal hatching so it stays visually
    distinct from both solid-grey ``Missense_Mutation`` and white wild-type."""

    NOT_ASSESSED_HATCH = "///"
    """Diagonal hatch pattern drawn over unobserved (not assessed) cells."""

    NOT_ASSESSED_HATCH_COLOR = "#8C8C8C"
    """Stroke colour of the diagonal hatch lines on unobserved cells."""

    NOT_ASSESSED_STYLE = {
        "facecolor": NOT_ASSESSED_COLOR,
        "edgecolor": NOT_ASSESSED_HATCH_COLOR,
        "hatch": NOT_ASSESSED_HATCH,
        "linewidth": 0.4,
    }
    """Legend swatch specification matching hatched ``Not assessed`` cells."""

    ALL_MUTATION_CMAP = NONSYNONYMOUS_CMAP | {
        "Silent": "#eeeeee",
        "3'UTR": "#bbbbcc",
        "5'UTR": "#bbbbcc",
        "IGR": "#bbbbcc",
        "Intron": "#bbbbcc",
        "RNA": "#bbbbcc",
    }

    CNV_CMAP = {"AMP": "salmon", "DEL": "steelblue", "AMP&DEL": "gray"}

    # Canonical six-class substitution colours (COSMIC SBS-6 convention), so
    # Ti/Tv plots use the same C>A/C>T/... colours everywhere.
    TITV_CMAP = {
        "C>A": "#02BCED",  # sky blue
        "C>G": "#1A1A1A",  # near-black
        "C>T": "#E32926",  # red
        "T>A": "#999999",  # grey
        "T>C": "#A1CE63",  # green
        "T>G": "#EDBFC2",  # pink
    }

    # Coarse functional grouping of Variant_Classification (domain fact; defined
    # in core.variant_groups). Aliased here so existing
    # ``ColorManager.FUNCTIONAL_GROUP`` / ``.FUNCTIONAL_ORDER`` callers keep working.
    FUNCTIONAL_GROUP = FUNCTIONAL_GROUP
    FUNCTIONAL_ORDER = FUNCTIONAL_ORDER

    FUNCTIONAL_CMAP = {
        "Missense": "#7F7F7F",  # grey (matches Missense_Mutation)
        "Truncating": "#C0392B",  # deep red (LoF)
        "Splice": "#D0875D",  # brown (matches Splice_Site)
        "In-frame": "#ADDBEA",  # light blue (matches In_Frame_Del)
        "Silent": "#D9D9D9",  # light grey
        "Other": "#BBBBCC",  # muted non-coding
    }

    # Labels written by SmallVariationTable.collapse_classes().
    COLLAPSED_CMAP = {
        "Missense": FUNCTIONAL_CMAP["Missense"],
        "Truncating": FUNCTIONAL_CMAP["Truncating"],
        "In-frame": FUNCTIONAL_CMAP["In-frame"],
        "Multi_Hit": NONSYNONYMOUS_CMAP["Multi_Hit"],
        "Other": FUNCTIONAL_CMAP["Other"],
        "Unknown": NONSYNONYMOUS_CMAP["Unknown"],
    }

    predefined_cmaps = {
        "all_mutation": ALL_MUTATION_CMAP,
        "nonsynonymous": NONSYNONYMOUS_CMAP,
        "cnv": CNV_CMAP,
        "titv": TITV_CMAP,
        "functional": FUNCTIONAL_CMAP,
        "collapsed": COLLAPSED_CMAP,
    }

    def __init__(self):
        """Initialize ColorManager with empty custom colormap registry."""
        self.custom_cmaps = {}

    def add_cmap(self, name: str, cmap: dict[str, str]) -> None:
        """
        Register a custom colormap for later use.

        Parameters
        ----------
        name : str
            Name identifier for the colormap.
        cmap : dict[str, str]
            Dictionary mapping categories to color values.
        """
        self.custom_cmaps[name] = cmap

    def get_cmap(
        self, name: str, factor: float | None = None, alpha: float | None = None
    ) -> dict[str, str]:
        """
        Retrieve a colormap by name, optionally adjusting brightness and simulated alpha.

        Parameters
        ----------
        name : str
            Name of the colormap to retrieve.
        factor : float, optional
            Brightness factor (>1 = brighter, <1 = darker).
        alpha : float, optional
            Simulated alpha blending with white background (0–1).

        Returns
        -------
        dict[str, str]
            Adjusted color mapping.
        """
        if name in self.custom_cmaps:
            cmap = self.custom_cmaps[name]
        elif name in self.predefined_cmaps:
            cmap = self.predefined_cmaps[name]
        else:
            raise ValueError(f"Unknown colormap: {name}")

        adjusted_cmap = {}

        for k, v in cmap.items():
            color = v
            if factor is not None:
                color = self.adjust_color_brightness(color, factor)
            if alpha is not None:
                color = self.simulate_alpha_blend(color, alpha)
            adjusted_cmap[k] = color

        return adjusted_cmap

    def simulate_alpha_blend(
        self, color: str, alpha: float, background: str = "#FFFFFF"
    ) -> str:
        """
        Simulate alpha blending of a foreground color over a background color.

        Blends the foreground and background colors using the given alpha value
        and returns the resulting opaque color in hex format.

        Parameters
        ----------
        color : str
            Foreground color (any valid matplotlib color string).
        alpha : float
            Opacity of the foreground color (0 = fully transparent, 1 = fully opaque).
        background : str, default "#FFFFFF"
            Background color to blend against.

        Returns
        -------
        str
            Blended color in hex format.
        """
        fg_rgb = to_rgb(color)  # handles both hex and color name
        bg_rgb = to_rgb(background)
        blended_rgb = [(alpha * f + (1 - alpha) * b) for f, b in zip(fg_rgb, bg_rgb)]
        return to_hex(tuple(blended_rgb))

    def generate_categorical_cmap(
        self,
        data: pd.DataFrame | pd.Series,
        custom_cmap: dict[str, str] | None = None,
        default_palette: str = "Set1",
    ) -> dict[str, str]:
        """
        Generate color mapping for categorical data.

        Automatically creates a color mapping for unique categories in the data,
        with optional custom color overrides.

        Parameters
        ----------
        data : pandas.DataFrame or pandas.Series
            Data containing categorical values.
        custom_cmap : dict[str, str], optional
            Custom color mapping to override defaults.
        default_palette : str, default "Set1"
            Name of seaborn palette for default colors.

        Returns
        -------
        dict[str, str]
            Mapping from categories to color values.
        """
        # Get unique categories
        if isinstance(data, pd.DataFrame):
            unique_categories = pd.unique(data.values.ravel())
        else:
            unique_categories = data.unique()

        # Remove NaN values
        unique_categories = [cat for cat in unique_categories if pd.notna(cat)]

        # Generate default colors
        palette = sns.color_palette(default_palette, len(unique_categories))
        default_color_dict = {}
        for i, cat in enumerate(unique_categories):
            # Convert RGB tuple to hex string
            rgb_color = palette[i]
            default_color_dict[cat] = to_hex(rgb_color)

        # Override with custom mapping if provided
        if custom_cmap:
            for category, color in custom_cmap.items():
                if category in default_color_dict:
                    default_color_dict[category] = color

        return default_color_dict

    def extend_cmap(self, cmap: dict[str, str], labels: list) -> dict[str, str]:
        """
        Return ``cmap`` plus a visible color for every label it does not name.

        A label with a predefined color (``COLLAPSED_CMAP``, ``FUNCTIONAL_CMAP``,
        then ``ALL_MUTATION_CMAP``) gets that one. Any other label gets the
        palette color that differs most from white and from the colors in use.

        Parameters
        ----------
        cmap : dict[str, str]
            Color mapping to extend; it is not modified.
        labels : list
            Labels that need a color.

        Returns
        -------
        dict[str, str]
            Extended color mapping.
        """
        # FUNCTIONAL_CMAP overrides the near-white Silent of ALL_MUTATION_CMAP,
        # which disappears once cells are only a pixel or two wide.
        predefined = self.ALL_MUTATION_CMAP | self.FUNCTIONAL_CMAP | self.COLLAPSED_CMAP
        unnamed = sorted((label for label in labels if label not in cmap), key=str)
        extended = cmap | {
            label: predefined[label] for label in unnamed if label in predefined
        }
        palette = [*sns.color_palette("tab20"), *sns.color_palette("tab20b")]
        for label in unnamed:
            if label in extended:
                continue
            used = np.array([to_rgb(color) for color in ["white", *extended.values()]])
            extended[label] = to_hex(
                max(palette, key=lambda c: np.linalg.norm(used - c, axis=1).min())
            )
        return extended

    def apply_cmap_to_data(
        self,
        data: pd.DataFrame | pd.Series,
        cmap: dict[str, str],
        missing_color: str = "#FFFFFF",
    ) -> pd.DataFrame | pd.Series:
        """
        Apply color mapping to data values.

        Parameters
        ----------
        data : pandas.DataFrame or pandas.Series
            Data to apply color mapping to.
        cmap : dict[str, str]
            Color mapping dictionary.
        missing_color : str, default "#FFFFFF"
            Color for missing or unmapped values.

        Returns
        -------
        pandas.DataFrame or pandas.Series
            Data with values replaced by corresponding colors.
        """
        return data.map(lambda x: cmap.get(x, missing_color))

    def create_matplotlib_cmap(
        self, categories: list[str], colors: list[str], unknown_color: str = "white"
    ) -> ListedColormap:
        """
        Create matplotlib ListedColormap from categories and colors.

        Parameters
        ----------
        categories : list[str]
            List of category names.
        colors : list[str]
            Corresponding list of color values.
        unknown_color : str, default "white"
            Color for unknown/unmapped categories.

        Returns
        -------
        matplotlib.colors.ListedColormap
            Matplotlib colormap object.
        """
        color_list = list(colors)
        color_list.append(unknown_color)  # add color for unknown categories
        return ListedColormap(color_list)

    def adjust_color_brightness(self, color: str, factor: float) -> str:
        """
        Adjust the brightness of a color using HLS color space.

        Parameters
        ----------
        color : str
            Any valid matplotlib color (hex, name, etc.)
        factor : float
            Brightness adjustment factor:
            - 1.0 = no change
            - <1.0 = darker
            - >1.0 = brighter

        Returns
        -------
        str
            Adjusted color in hex format
        """
        # Convert color to HLS and adjust brightness
        red, green, blue = to_rgb(color)
        hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
        lightness = max(0, min(1, lightness * factor))

        # Convert back to hex
        adjusted = colorsys.hls_to_rgb(hue, lightness, saturation)
        return to_hex(adjusted)

    def generate_cmap_from_list(
        self, categories: list[Any], cmap_name: str = "tab20", as_hex: bool = True
    ) -> dict[str, str]:
        """
        Generate a color mapping dictionary from a list of categories using a matplotlib colormap.

        This method automatically creates evenly spaced colors from the specified colormap
        and maps them to the provided categories. Very useful for creating consistent
        color mappings for categorical data like case_IDs, sample_types, etc.

        Parameters
        ----------
        categories : list
            List of unique categories to create color mapping for
        cmap_name : str, default "tab20"
            Name of matplotlib colormap to use. Popular choices:
            - "tab20": 20 distinct colors, good for many categories
            - "Set1": 9 bright colors, good for fewer categories
            - "Set3": 12 pastel colors
            - "viridis", "plasma": continuous colormaps
        as_hex : bool, default True
            If True, return colors as hex strings. If False, return as RGBA tuples.

        Returns
        -------
        dict
            Dictionary mapping categories to color values

        Examples
        --------
        >>> cm = ColorManager()
        >>> case_ids = ["LUAD_001", "LUAD_002", "ASC_001", "ASC_002"]
        >>> colors = cm.generate_cmap_from_list(case_ids, "tab20")
        >>> print(colors)
        {"LUAD_001": "#1f77b4", "LUAD_002": "#ff7f0e", ...}

        >>> # For many categories, tab20 works well
        >>> many_categories = [f"sample_{i}" for i in range(15)]
        >>> colors = cm.generate_cmap_from_list(many_categories, "tab20")

        >>> # For fewer categories, Set1 gives more distinct colors
        >>> few_categories = ["Control", "Treatment", "Placebo"]
        >>> colors = cm.generate_cmap_from_list(few_categories, "Set1")
        """

        # Get the colormap
        cmap = colormaps.get_cmap(cmap_name)

        # Generate evenly spaced values for the colormap
        num_categories = len(categories)
        if num_categories == 0:
            return {}

        # For discrete colormaps like tab20, use integer indices
        # For continuous colormaps, use linspace
        if cmap_name.startswith(("tab", "Set", "Pastel", "Dark2", "Paired")):
            # Discrete colormap - use indices with modulo for cycling
            # Use getattr to safely get N attribute, fallback to reasonable number
            cmap_size = getattr(cmap, "N", 20)
            color_values = [cmap(i % cmap_size) for i in range(num_categories)]
        else:
            # Continuous colormap - use evenly spaced values
            color_values = [
                cmap(i / max(1, num_categories - 1)) for i in range(num_categories)
            ]

        # Create the mapping dictionary
        color_dict = {}
        for category, color_rgba in zip(categories, color_values):
            if as_hex:
                # Convert RGBA to hex string
                color_dict[str(category)] = mcolors.to_hex(color_rgba)
            else:
                # Keep as RGBA tuple
                color_dict[str(category)] = color_rgba

        return color_dict
