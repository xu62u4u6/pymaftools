from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps

from . import style
from .BasePlot import BasePlot


def _closest_available_lengths(
    gene: str,
    aa_length: int,
    protein_domains_path=None,
) -> str:
    """Return a human-readable summary of closest protein lengths in a domain CSV."""
    domain_path = (
        Path(protein_domains_path)
        if protein_domains_path is not None
        else Path(__file__).resolve().parents[1] / "data" / "protein_domains.csv"
    )
    try:
        domain_table = pd.read_csv(domain_path, index_col=0, low_memory=False)
    except Exception:
        return "unavailable (could not read protein domains table)"

    required_cols = {"HGNC", "aa.length"}
    missing = sorted(required_cols - set(domain_table.columns))
    if missing:
        return f"unavailable (domain table missing column(s): {missing})"

    available = (
        pd.to_numeric(
            domain_table.loc[domain_table["HGNC"].eq(gene), "aa.length"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .unique()
    )
    if not len(available):
        return "none for this gene"
    distance = min(abs(int(length) - int(aa_length)) for length in available)
    closest = sorted(
        int(length)
        for length in available
        if abs(int(length) - int(aa_length)) == distance
    )
    return ", ".join(map(str, closest))


def resolve_lollipop_domains(
    maf,
    gene: str,
    aa_length: int,
    protein_domains_path=None,
) -> list[dict]:
    """Fetch protein domains for ``gene`` at ``aa_length``, warning on length mismatch."""
    try:
        domains, _ = maf.get_domain_info(gene, aa_length, protein_domains_path)
        return list(domains)
    except ValueError as error:
        if "No domain info found" not in str(error):
            raise
        closest_text = _closest_available_lengths(
            gene, aa_length, protein_domains_path=protein_domains_path
        )
        warnings.warn(
            f"No protein domains found for {gene} at requested protein length "
            f"{aa_length}; closest available length(s): {closest_text}. "
            "Plotting mutations without domains.",
            UserWarning,
            stacklevel=3,
        )
        return []


class LollipopPlot(BasePlot):
    """
    LollipopPlot class for creating protein domain and mutation visualizations.

    This class provides functionality for visualizing protein domains and mutations
    as lollipop plots, inheriting unified legend management and save functionality
    from BasePlot.
    """

    def __init__(
        self,
        protein_name,
        protein_length,
        domains,
        mutations,
        config=None,
        domain_label_map=None,
        mutation_label_map=None,
        transcript=None,
        mutations_left_out=None,
    ):
        """
        Initialize a new LollipopPlot object.

        Parameters
        ----------
        protein_name : str
            Protein name.
        protein_length : int
            Protein amino acid length.
        domains : list
            Domains data list.
        mutations : list
            Mutation data list.
        config : dict, optional
            Configuration for plot.
        domain_label_map : dict, optional
            Dictionary to map original domain labels to custom display names.
            Example: ``{"P53": "DNA binding region", "Transactivation": "TAD domain"}``.
        mutation_label_map : dict, optional
            Dictionary to map original mutation types to custom display names.
            Example: ``{"Missense_Mutation": "Missense", "Nonsense_Mutation": "Nonsense"}``.
        transcript : str, optional
            ID of the transcript the positions refer to; shown on the x-axis and
            in :meth:`summary`.
        mutations_left_out : dict, optional
            Number of the gene's mutations that are not in ``mutations``, by
            reason, e.g. ``{"on other transcripts": 62}``. Stated above the plot
            and in :meth:`summary`.
        """
        # Initialize BasePlot
        super().__init__()

        self.protein_name = protein_name
        self.protein_length = protein_length
        self.transcript = transcript
        self.mutations_left_out = dict(mutations_left_out or {})
        self.domains = list(domains)
        self.mutations = list(mutations)

        # Store label mappings for custom legend names
        self.domain_label_map = domain_label_map or {}
        self.mutation_label_map = mutation_label_map or {}

        # --- Default Configuration ---
        self._default_config = {
            "figsize": (15, 5),
            "domain_cmap_name": "tab20c",  # Default colormap for domains
            "backbone_y": 0,
            "domain_bottom_y": -0.05,
            "domain_height": 0.1,
            "min_lollipop_candy_y_offset": 0.05,  # Offset above domain top
            "max_additional_scaled_height": 0.8,
            "legend_domain_bbox": (1.02, 1.0),
            "legend_mutation_bbox": (1.02, 0.7),
            "tight_layout_rect": [0, 0, 0.88, 1],
            "legend": True,
            "legend_width": 0.18,
        }
        # Merge user config with defaults
        self.config = self._default_config.copy()
        if config:
            self.config.update(config)

        # Calculated Attributes
        self.domain_top_y = (
            self.config["domain_bottom_y"] + self.config["domain_height"]
        )
        self.min_lollipop_candy_y = (
            self.domain_top_y + self.config["min_lollipop_candy_y_offset"]
        )
        self.max_mutation_count = self._calculate_max_mutation_count()
        self.domain_colors = self._generate_domain_colors()

        # Use predefined NONSYNONYMOUS_CMAP from ColorManager
        self.color_manager.add_cmap(
            "lollipop_mutations", self.color_manager.get_cmap("nonsynonymous")
        )

        # Placeholders for plot objects
        self.ax_main = None

    def _calculate_max_mutation_count(self):
        """Calculate the maximum mutation count from the mutations list."""
        if not self.mutations:
            return 1
        # Ensure max_mutation_count is at least 1 if there are mutations
        max_count = max(max(m.get("count", 0) for m in self.mutations), 1)
        return max_count

    def _generate_domain_colors(self):
        """Generate a color mapping for unique domain labels."""
        if not self.domains:
            return {}
        unique_domain_labels = sorted(
            list(set(d.get("Label", "Unknown") for d in self.domains))
        )
        cmap_name = self.config["domain_cmap_name"]
        num_labels = len(unique_domain_labels)

        try:
            # Adjust cmap name based on number of labels if needed (e.g., Pastel1 has limited colors)
            if "Set2" in cmap_name and num_labels > 9:
                print(
                    f"Warning: '{cmap_name}' might not have enough distinct colors for {num_labels} domains. Consider 'tab10' or 'tab20'."
                )
            if num_labels == 0:
                return {}
            domain_cmap = colormaps.get_cmap(cmap_name).resampled(num_labels)
        except ValueError:
            print(f"Warning: Colormap '{cmap_name}' failed. Using 'viridis'.")
            domain_cmap = colormaps.get_cmap("viridis").resampled(num_labels)

        return {label: domain_cmap(i) for i, label in enumerate(unique_domain_labels)}

    def _setup_plot(self, ax=None, fig=None):
        """Initialize plot with proper figure handling."""
        if ax is None or fig is None:
            if self.config.get("legend", True):
                self.fig, self.ax_main, self.ax_legend = style.fig_with_legend(
                    self.config["figsize"],
                    legend_width=self.config.get("legend_width", 0.18),
                )
            else:
                self.fig, self.ax_main = plt.subplots(figsize=self.config["figsize"])
                self.ax_legend = None
        else:
            self.fig = fig
            self.ax_main = ax

        self.ax_main.set_xlim(-10, self.protein_length + 10)
        self.ax_main.set_ylim(
            self.config["domain_bottom_y"] - 0.1,
            self.min_lollipop_candy_y
            + self.config["max_additional_scaled_height"]
            + 0.1,
        )
        position_label = "Amino Acid Position"
        if self.transcript:
            position_label += f" ({self.transcript})"
        self.ax_main.set_xlabel(position_label, fontsize=12)
        self.ax_main.set_title(
            f"Protein Domains and Mutations for {self.protein_name}",
            fontsize=16,
            pad=20,
        )

        left_out_note = self._left_out_note()
        if left_out_note:
            # In the gap that the title padding leaves above the axes.
            self.ax_main.annotate(
                left_out_note,
                xy=(0.5, 1),
                xycoords="axes fraction",
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        # Smart Y-axis tick handling to avoid duplicate labels
        if self.max_mutation_count <= 5:
            # For small mutation counts, use integer steps
            mutation_counts = list(range(self.max_mutation_count + 1))
            num_ticks = len(mutation_counts)
        else:
            # For larger mutation counts, use 5-6 evenly spaced ticks
            num_ticks = min(6, self.max_mutation_count + 1)
            mutation_counts = np.round(
                np.linspace(0, self.max_mutation_count, num=num_ticks)
            ).astype(int)
            # Remove duplicates while preserving order
            mutation_counts = list(dict.fromkeys(mutation_counts))
            num_ticks = len(mutation_counts)

        # Place each tick with the same formula as the lollipop heads, so a
        # head of count c sits exactly on tick c (a linspace from the backbone
        # put count 1 between ticks 1 and 2).
        y_ticks = [
            self.min_lollipop_candy_y
            + (count / self.max_mutation_count)
            * self.config["max_additional_scaled_height"]
            for count in mutation_counts
        ]

        self.ax_main.set_yticks(y_ticks)
        self.ax_main.set_yticklabels(mutation_counts)
        self.ax_main.set_ylabel("Mutation Count", fontsize=12)

        # Hide unnecessary spines
        for spine in ["top", "right", "left"]:
            self.ax_main.spines[spine].set_visible(False)

    def _plot_backbone(self):
        """Plot protein backbone line."""
        if self.ax_main is None:
            return
        self.ax_main.plot(
            [0, self.protein_length],
            [self.config["backbone_y"], self.config["backbone_y"]],
            color="black",
            linewidth=6,
            solid_capstyle="round",
            zorder=1,
        )

    def _plot_domains(self):
        """Plot domains and add to legend manager with custom labels."""
        if self.ax_main is None:
            return
        domain_colors = {}

        for domain in self.domains:
            start = domain.get("Start")
            end = domain.get("End")
            label = domain.get("Label", "Unknown")
            if start is None or end is None:
                continue  # Skip if data missing

            domain_color = self.domain_colors.get(label, "lightgrey")
            rect = patches.Rectangle(
                (start, self.config["domain_bottom_y"]),
                end - start,
                self.config["domain_height"],
                linewidth=1,
                edgecolor="black",
                facecolor=domain_color,
                zorder=2,
            )
            self.ax_main.add_patch(rect)

            # Use custom label if available, otherwise use original label
            display_label = self.domain_label_map.get(label, label)
            domain_colors[display_label] = domain_color

        # Add domain legend to LegendManager
        if domain_colors:
            self.add_legend("Domains", domain_colors)

    def _plot_mutations(self):
        """Plot lollipop sticks and candies and add to legend manager with custom labels."""
        if self.ax_main is None:
            return
        mutation_colors = {}

        for mutation in self.mutations:
            pos = mutation.get("position")
            m_type = mutation.get("type", "Other")
            count = mutation.get("count", 0)
            if pos is None:
                continue  # Skip if data missing

            mutation_color = self.color_manager.get_cmap("lollipop_mutations").get(
                m_type, "#CCCCCC"
            )

            # Calculate lollipop top Y position
            scaled_height_addition = (count / self.max_mutation_count) * self.config[
                "max_additional_scaled_height"
            ]
            lollipop_top_y = self.min_lollipop_candy_y + scaled_height_addition

            # Draw lollipop stick (zorder=0, bottom layer)
            self.ax_main.plot(
                [pos, pos],
                [self.config["backbone_y"], lollipop_top_y],
                color="grey",
                linewidth=1,
                zorder=0,
            )

            # Draw lollipop candy (zorder=3, top layer)
            marker_size = (
                50 + (count / self.max_mutation_count) * 100
            )  # Optional scaling
            self.ax_main.scatter(
                pos,
                lollipop_top_y,
                color=mutation_color,
                s=marker_size,
                zorder=3,
                edgecolors="black",
                linewidth=0.5,
            )

            # Use custom label if available, otherwise use original mutation type
            display_label = self.mutation_label_map.get(m_type, m_type)
            mutation_colors[display_label] = mutation_color

        # Add mutation legend to LegendManager
        if mutation_colors:
            self.add_legend("Mutation Types", mutation_colors)

    def plot(self, ax=None, fig=None):
        """
        Plot lollipop plot with protein domains and mutations.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on.
        fig : matplotlib.figure.Figure, optional
            Figure to use.

        Returns
        -------
        self : LollipopPlot
            Returns self for method chaining.
        """
        self._setup_plot(ax=ax, fig=fig)
        if self.ax_main is None:
            print("Error: Plot setup failed.")
            return self

        self._plot_mutations()
        self._plot_backbone()
        self._plot_domains()

        # Use inherited legend plotting functionality
        if hasattr(self, "ax_legend") and self.ax_legend is not None:
            # If we have a dedicated legend axis, use it
            self.plot_all_legends(
                ax=self.ax_legend,
                fontsize=10,
                title_fontsize=12,
                start_y=0.98,
                rect_height=0.04,
                item_offset_y=0.07,
                title_offset_y=0.09,
                legend_gap=0.06,
            )
        else:
            # Otherwise, create a simple layout adjustment
            try:
                if self.fig is not None:
                    self.fig.tight_layout(rect=self.config["tight_layout_rect"])
            except (ValueError, AttributeError) as e:
                print(
                    f"Warning: tight_layout failed. Legends might overlap or be cut off. Error: {e}"
                )
                # Fallback to default tight_layout if rect causes issues
                try:
                    if self.fig is not None:
                        self.fig.tight_layout()
                except Exception as e2:
                    print(f"Warning: Default tight_layout also failed. Error: {e2}")

        return self

    def _mutation_totals(self):
        """``(drawn, drawn + left out)`` mutation counts."""
        drawn = sum(int(mutation.get("count", 0)) for mutation in self.mutations)
        return drawn, drawn + sum(self.mutations_left_out.values())

    def _left_out_note(self):
        """One line on the mutations not drawn; ``None`` when all are."""
        if not self.mutations_left_out:
            return None
        drawn, total = self._mutation_totals()
        reasons = " and ".join(
            f"{count} {reason}" for reason, count in self.mutations_left_out.items()
        )
        return f"{drawn} of {total} mutations; {reasons} not shown"

    def _plot_summary(self, dpi):
        """Protein and transcript whose amino-acid positions are drawn, and how
        many of the gene's mutations that covers."""
        drawn, total = self._mutation_totals()
        left_out_note = self._left_out_note()
        return {
            "protein_name": self.protein_name,
            "protein_length": self.protein_length,
            "transcript": self.transcript,
            "n_mutations_shown": drawn,
            "n_mutations_total": total,
            "warnings": [left_out_note] if left_out_note else [],
        }

    def show(self):
        """
        Show the plot.

        Returns
        -------
        self : LollipopPlot
            Returns self for method chaining.
        """
        if self.fig is not None:
            plt.show()
        else:
            print("Error: Plot has not been generated yet. Call plot() first.")
        return self

    @classmethod
    def plot_multi_cohort(
        cls,
        gene,
        cohorts_data,
        figsize=(20, 15),
        width_ratios=None,
        config=None,
        domain_label_map=None,
        mutation_label_map=None,
        save_path=None,
        dpi=300,
        title=None,
    ):
        """
        Create lollipop plots for multiple cohorts with unified legend.

        Parameters
        ----------
        gene : str
            Gene name.
        cohorts_data : dict
            Dictionary with cohort names as keys and values as tuples:
            ``(AA_length, mutations_data, domains_data, refseq_ID)``.
        figsize : tuple, default (20, 15)
            Figure size.
        width_ratios : list, default [9, 1]
            Width ratios for main plots and legend.
        config : dict, optional
            Configuration options.
        domain_label_map : dict, optional
            Dictionary to map original domain labels to custom display names.
        mutation_label_map : dict, optional
            Dictionary to map original mutation types to custom display names.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default 300
            DPI for saving.
        title : str, optional
            Title for the figure.

        Returns
        -------
        LollipopPlot
            The main plot instance with unified legends.

        Examples
        --------
        >>> cohorts_data = {
        ...     'LUAD': (AA_length, mutations_data, domains_data, refseq_ID),
        ...     'ASC': (AA_length, mutations_data, domains_data, refseq_ID),
        ...     'LUSC': (AA_length, mutations_data, domains_data, refseq_ID),
        ... }
        >>> plot = LollipopPlot.plot_multi_cohort('TP53', cohorts_data)
        """
        from matplotlib.gridspec import GridSpec

        width_ratios = [9, 1] if width_ratios is None else list(width_ratios)
        n_cohorts = len(cohorts_data)
        if n_cohorts == 0:
            raise ValueError("No cohort data provided")

        def _normalize_transcript_id(value):
            if value is None:
                return None
            try:
                if pd.isna(value):
                    return None
            except (TypeError, ValueError):
                pass
            text = str(value).strip()
            if (
                not text
                or text.upper() in {"NA", "NAN", "NONE", "NULL"}
                or text in {".", "-"}
            ):
                return None
            return text

        entries = [
            (cohort_name, aa_len, _normalize_transcript_id(refseq_id))
            for cohort_name, (aa_len, _muts, _doms, refseq_id) in cohorts_data.items()
        ]
        distinct_transcripts = list(
            dict.fromkeys(
                transcript for _, _, transcript in entries if transcript is not None
            )
        )
        distinct_lengths = list(dict.fromkeys(aa_len for _, aa_len, _ in entries))
        if len(distinct_transcripts) > 1 or len(distinct_lengths) > 1:
            details = "; ".join(
                f"{name}: transcript="
                f"{transcript if transcript is not None else '<missing>'}, "
                f"AA_length={aa_len}"
                for name, aa_len, transcript in entries
            )
            if len(distinct_transcripts) > 1:
                raise ValueError(
                    f"Cannot overlay cohorts for {gene} using different transcripts "
                    f"({details}). Amino-acid positions from different transcripts are "
                    "incompatible; align all cohorts to the same transcript first "
                    f"(e.g. maf.get_protein_info({gene!r}, "
                    f"transcript={distinct_transcripts[0]!r}))."
                )
            raise ValueError(
                f"Cannot overlay cohorts for {gene} with mismatched protein lengths "
                f"({details}). Align all cohorts to the same transcript and protein "
                "length before calling plot_multi_cohort "
                f"(e.g. maf.get_protein_info({gene!r}, transcript=...))."
            )
        shared_transcript = distinct_transcripts[0] if distinct_transcripts else None

        # Create figure with GridSpec
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(
            n_cohorts,
            2,
            width_ratios=width_ratios,
            height_ratios=[1] * n_cohorts,
            wspace=0.02,
            hspace=0.5,
        )

        # Create main plot instance for legend management
        first_cohort_data = list(cohorts_data.values())[0]
        AA_length, mutations_data, domains_data, _ = first_cohort_data

        main_plot = cls(
            protein_name=gene,
            protein_length=AA_length,
            domains=domains_data,
            mutations=mutations_data,
            config=config,
            domain_label_map=domain_label_map,
            mutation_label_map=mutation_label_map,
            transcript=shared_transcript,
        )

        # Set up main plot with figure
        main_plot.fig = fig
        main_plot.ax_legend = fig.add_subplot(
            gs[:, 1]
        )  # Legend spans all rows, right column

        # Create individual plots for each cohort
        cohort_plots = []
        all_mutation_colors = {}
        all_domain_colors = {}
        first_ax = None

        for i, (cohort_name, cohort_data) in enumerate(cohorts_data.items()):
            AA_length, mutations_data, domains_data, refseq_ID = cohort_data

            # Create subplot for this cohort, sharing x-axis
            if i == 0:
                ax = fig.add_subplot(gs[i, 0])
                first_ax = ax
            else:
                ax = fig.add_subplot(gs[i, 0], sharex=first_ax)

            # Create plot instance for this cohort
            cohort_plot = cls(
                protein_name=f"{gene} - {cohort_name}",
                protein_length=AA_length,
                domains=domains_data,
                mutations=mutations_data,
                config=config,
                domain_label_map=domain_label_map,
                mutation_label_map=mutation_label_map,
                transcript=shared_transcript,
            )

            # Plot without legend (will be unified later)
            cohort_plot._setup_plot(ax=ax, fig=fig)
            cohort_plot._plot_mutations()
            cohort_plot._plot_backbone()
            cohort_plot._plot_domains()

            # Set cohort name as title
            ax.set_title(f"{cohort_name}", fontsize=14, pad=10)

            # Hide x-axis labels and ticks for all but the last plot
            if i < n_cohorts - 1:
                ax.set_xlabel("")
                plt.setp(ax.get_xticklabels(), visible=False)

            # Collect colors for unified legend with custom labels
            # Merge domain colors
            for domain in domains_data:
                label = domain.get("Label", "Unknown")
                if label in cohort_plot.domain_colors:
                    # Use custom label if available, otherwise use original label
                    display_label = (
                        domain_label_map.get(label, label)
                        if domain_label_map
                        else label
                    )
                    all_domain_colors[display_label] = cohort_plot.domain_colors[label]

            # Merge mutation colors
            mutation_types = set(m.get("type", "Other") for m in mutations_data)
            for m_type in mutation_types:
                if m_type in cohort_plot.color_manager.get_cmap("lollipop_mutations"):
                    # Use custom label if available, otherwise use original mutation type
                    display_label = (
                        mutation_label_map.get(m_type, m_type)
                        if mutation_label_map
                        else m_type
                    )
                    all_mutation_colors[display_label] = (
                        cohort_plot.color_manager.get_cmap("lollipop_mutations")[m_type]
                    )

            cohort_plots.append(cohort_plot)

        # Add unified legends to main plot
        if all_domain_colors:
            main_plot.add_legend("Domains", all_domain_colors)
        if all_mutation_colors:
            main_plot.add_legend("Mutation Types", all_mutation_colors)

        # Plot unified legends on the right axis
        if main_plot.ax_legend is not None:
            main_plot.plot_all_legends(
                ax=main_plot.ax_legend,
                fontsize=10,
                title_fontsize=12,
                legend_spacing=0.2,
                item_spacing=0.04,
            )

        # Set main title
        if title:
            fig.suptitle(f"Lollipop Plots for Gene: {gene}", fontsize=16, y=0.98)

        # Adjust layout
        try:
            # Use bbox_inches='tight' instead of tight_layout for better compatibility
            # with complex layouts and suptitle
            pass  # Skip tight_layout to avoid warnings with complex layouts
        except Exception as e:
            print(f"Warning: tight_layout failed: {e}")

        # Save if requested
        if save_path:
            try:
                format_ext = Path(save_path).suffix.lstrip(".").lower() or None
                pil_kwargs = {"compression": "tiff_lzw"} if format_ext == "tiff" else {}

                fig.savefig(
                    save_path,
                    dpi=dpi,
                    bbox_inches="tight",
                    format=format_ext,
                    pil_kwargs=pil_kwargs,
                )
                print(f"[INFO] Figure saved to: {save_path}")
            except Exception as e:
                print(f"Error while saving figure: {e}")

        return main_plot
