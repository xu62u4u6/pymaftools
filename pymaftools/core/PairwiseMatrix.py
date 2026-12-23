from __future__ import annotations

import networkx as nx
import pandas as pd
from .._deprecation import warn_deprecated
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from typing import Any
import matplotlib.gridspec as gridspec
import os


def _resolve_group_cmap(
    groups: pd.Series | np.ndarray,
    group_cmap: dict[str, str] | None,
) -> dict[Any, str]:
    """Return colors for every observed non-missing group."""
    labels = pd.Series(np.asarray(groups)).dropna().drop_duplicates().tolist()
    colors = sns.color_palette("tab10", n_colors=max(len(labels), 1)).as_hex()
    resolved = dict(zip(labels, colors))
    if group_cmap is not None:
        resolved.update(group_cmap)
    return resolved


class PairwiseMatrix(pd.DataFrame):
    """
    Base class for pairwise matrices.

    A ``pd.DataFrame`` subclass that represents a symmetric pairwise matrix
    (e.g., co-occurrence or similarity) between samples or features.
    """

    @property
    def _constructor(self) -> type[PairwiseMatrix]:
        return PairwiseMatrix


class CooccurrenceMatrix(PairwiseMatrix):
    """
    Matrix of pairwise co-occurrence counts between features.

    A ``PairwiseMatrix`` subclass where each cell ``(i, j)`` stores the
    co-occurrence frequency or count between feature *i* and feature *j*.
    """

    # Not in ``attrs``: pandas compares attrs with ``==`` when it concatenates
    # (including to print a truncated frame), which raises for a DataFrame value.
    _metadata = ["jointly_observed"]

    jointly_observed: pd.DataFrame | None = None
    """Samples observed for both features of each pair, i.e. the frequency
    denominators. ``None`` when the source table had no ``ObservationMask`` (the
    denominator is then every sample) or for raw counts."""

    @property
    def _constructor(self) -> type[CooccurrenceMatrix]:
        return CooccurrenceMatrix


class SimilarityMatrix(PairwiseMatrix):
    """
    Matrix of pairwise similarity scores between samples.

    A ``PairwiseMatrix`` subclass where each cell ``(i, j)`` stores the
    similarity score (e.g., cosine similarity) between sample *i* and
    sample *j*. Provides methods for group-level similarity analysis,
    permutation testing, statistical comparison of group pairs, and
    visualization including heatmaps and network conversion.
    """

    @property
    def _constructor(self) -> type[SimilarityMatrix]:
        return SimilarityMatrix

    def _group_values(self, groups: pd.Series | np.ndarray) -> np.ndarray:
        """Return group labels in matrix row order.

        A Series indexed by sample IDs is aligned by its index, so metadata in
        a different order cannot silently mislabel samples; extra samples not
        in the matrix are ignored. Arrays, and Series with a default 0..n-1
        index (no sample identity, e.g. after ``reset_index(drop=True)``), are
        positional and must already be in matrix row order.
        """
        is_positional_series = isinstance(groups, pd.Series) and groups.index.equals(
            pd.RangeIndex(len(groups))
        )
        if isinstance(groups, pd.Series) and not is_positional_series:
            duplicated = groups.index[groups.index.duplicated()].unique()
            if len(duplicated):
                raise ValueError(
                    f"groups Series has duplicate sample IDs {list(duplicated[:5])}; "
                    "keep one label per sample."
                )
            missing = self.index.difference(groups.index)
            if len(missing):
                raise ValueError(
                    "groups Series is missing labels for matrix samples "
                    f"{list(missing[:5])}; index it by sample ID, or pass "
                    "groups.to_numpy() for labels already in matrix row order."
                )
            return groups.reindex(self.index).to_numpy()
        values = np.asarray(groups)
        if len(values) != len(self):
            raise ValueError("groups must contain one label per matrix row")
        return values

    def get_mean_group_similarity(
        self,
        groups: pd.Series | np.ndarray,
        group_order: np.ndarray | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Compute mean similarity between every pair of groups.

        Parameters
        ----------
        groups : pd.Series or np.ndarray
            Group label for each sample. A Series indexed by sample IDs is
            aligned to the matrix rows; an array (or a Series with a default
            0..n-1 index) must already be in matrix row order.
        group_order : array-like of str, optional
            Ordered list of unique group labels. If ``None``, derived from
            ``groups.unique()``.

        Returns
        -------
        pd.DataFrame
            Square DataFrame of shape ``(n_groups, n_groups)`` containing the
            mean pairwise similarity between each pair of groups.
        """
        groups = self._group_values(groups)
        if group_order is None:
            group_order = pd.unique(groups)

        result_df = pd.DataFrame(columns=group_order, index=group_order, dtype=float)
        n = len(group_order)
        for i in range(n):
            for j in range(n):
                cohort1, cohort2 = group_order[i], group_order[j]
                values = self.get_pair_values(groups, (cohort1, cohort2))
                result_df.loc[cohort1, cohort2] = (
                    values.mean() if values.size else np.nan
                )
        return result_df

    def get_pair_values(
        self,
        groups: pd.Series | np.ndarray,
        pair: tuple[str, str],
    ) -> np.ndarray:
        """Return unique, non-self similarity values for a group pair."""
        groups = self._group_values(groups)
        indices1 = np.flatnonzero(groups == pair[0])
        indices2 = np.flatnonzero(groups == pair[1])
        subset = self.iloc[indices1, indices2].to_numpy(dtype=float)
        if pair[0] == pair[1]:
            values = subset[np.triu_indices_from(subset, k=1)]
        else:
            values = subset.ravel()
        return values[~np.isnan(values)]

    def generate_permutation_list(
        self,
        groups: pd.Series,
        group_order: np.ndarray | list[str],
        n_permutations: int = 1000,
        random_state: int | None = None,
    ) -> list[pd.DataFrame]:
        """
        Generate group similarity matrices under random label permutations.

        Parameters
        ----------
        groups : pd.Series
            Group label for each sample.
        group_order : array-like of str
            Ordered list of unique group labels.
        n_permutations : int, default=1000
            Number of permutations to perform.

        Returns
        -------
        list of pd.DataFrame
            Each element is a group-mean similarity matrix computed from a
            random permutation of the group labels.
        """
        rng = np.random.default_rng(random_state)
        group_values = self._group_values(groups)
        permutation_list = []
        for _ in range(n_permutations):
            shuffled_groups = rng.permutation(group_values)
            permuted_similarity = self.get_mean_group_similarity(
                shuffled_groups, group_order
            )
            permutation_list.append(permuted_similarity)
        return permutation_list

    @staticmethod
    def calculate_group_similarity_pvalues(
        true_group_similarity: pd.DataFrame,
        permutation_list: list[pd.DataFrame],
        group_order: np.ndarray | list[str],
        tail: str = "right",
    ) -> pd.DataFrame:
        """
        Calculate permutation p-values for each pairwise group similarity.

        Parameters
        ----------
        true_group_similarity : pd.DataFrame
            Observed group-mean similarity matrix.
        permutation_list : list of pd.DataFrame
            Permuted group-mean similarity matrices from
            :meth:`generate_permutation_list`.
        group_order : array-like of str
            Ordered list of unique group labels.
        tail : {'right', 'left', 'two'}, default='right'
            Direction of the test. ``'right'`` tests whether the observed
            value is greater than expected by chance.

        Returns
        -------
        pd.DataFrame
            Matrix of p-values with the same shape as *true_group_similarity*.
            NaN where the observed value is undefined (e.g. a one-sample
            group); non-finite permutations are excluded from the denominator.

        Raises
        ------
        ValueError
            If *tail* is not one of ``'right'``, ``'left'``, or ``'two'``.
        """
        if not permutation_list:
            raise ValueError("permutation_list must not be empty")
        if tail not in ("right", "left", "two"):
            raise ValueError("tail must be 'right', 'left', or 'two'")
        pvalues_df = pd.DataFrame(index=group_order, columns=group_order, dtype=float)

        for g1 in group_order:
            for g2 in group_order:
                true_val = true_group_similarity.loc[g1, g2]
                permuted_vals = np.array(
                    [perm.loc[g1, g2] for perm in permutation_list], dtype=float
                )
                # NaN compares False everywhere: without this, an undefined
                # observed value (e.g. a one-sample group) or NaN permutations
                # would yield the minimum p-value 1 / (N + 1).
                permuted_vals = permuted_vals[np.isfinite(permuted_vals)]
                if not np.isfinite(true_val) or permuted_vals.size == 0:
                    pvalues_df.loc[g1, g2] = np.nan
                    continue

                if tail == "right":
                    extreme = np.count_nonzero(permuted_vals >= true_val)
                elif tail == "left":
                    extreme = np.count_nonzero(permuted_vals <= true_val)
                elif tail == "two":
                    diff = np.abs(true_val - permuted_vals.mean())
                    extreme = np.count_nonzero(
                        np.abs(permuted_vals - permuted_vals.mean()) >= diff
                    )
                else:
                    raise ValueError("tail must be 'right', 'left', or 'two'")

                pvalues_df.loc[g1, g2] = (extreme + 1) / (len(permuted_vals) + 1)

        return pvalues_df

    @staticmethod
    def plot_group_heatmap(
        result_df: pd.DataFrame,
        title: str,
        cmap: str = "Blues",
        tick_size: int = 14,
        fontsize: int = 14,
        annot_size: int = 14,
        mask_lower_triangle: bool = True,
        ax: Any | None = None,
        save_path: str | None = None,
        dpi: int = 300,
    ) -> None:
        """
        Plot a heatmap of group affinity matrix.

        Parameters
        ----------
        result_df : pd.DataFrame
            Group affinity matrix to plot.
        title : str
            Title for the heatmap.
        cmap : str, default='Blues'
            Colormap for the heatmap.
        tick_size : int, default=14
            Size of tick labels.
        fontsize : int, default=14
            Font size for title.
        annot_size : int, default=14
            Font size for annotations.
        mask_lower_triangle : bool, default=True
            Whether to mask the lower triangle.
        ax : matplotlib.axes.Axes, optional
            Existing axes to plot on.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default=300
            DPI for saved figure.

        Examples
        --------
        >>> AffinityMatrix.plot_group_heatmap(group_matrix, "Group Similarities")
        """
        result_df = result_df.astype(float)
        base_mask = result_df.isna()

        # Build lower triangular mask
        if mask_lower_triangle:
            lower_triangle_mask = np.tril(np.ones(result_df.shape), -1).astype(bool)
            combined_mask = base_mask | pd.DataFrame(
                lower_triangle_mask, index=result_df.index, columns=result_df.columns
            )
        else:
            combined_mask = base_mask

        # Draw the heatmap
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            result_df,
            cmap=cmap,
            mask=combined_mask,
            annot=True,
            fmt=".2f",
            annot_kws={"size": annot_size},
            ax=ax,
        )

        ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_size)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=tick_size)
        ax.set_title(title, fontsize=fontsize)

        # Save figure if save_path is specified
        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        if ax is None:
            plt.show()

    def plot_similarity_matrix(
        self,
        groups: pd.Series,
        figsize: tuple[int, int] = (20, 20),
        group_cmap: dict[str, str] | None = None,
        title: str = "Cosine Similarity",
        cmap: str = "coolwarm",
        ax: Any | None = None,
        save_path: str | None = None,
        dpi: int = 300,
    ) -> None:
        """
        Plot the similarity matrix with group annotations.

        Parameters
        ----------
        groups : pd.Series
            Group labels for each sample.
        figsize : tuple of int, default=(20, 20)
            Figure size as (width, height).
        group_cmap : dict, optional
            Color overrides for groups. Unspecified groups receive colors from
            a categorical palette.
        title : str, default='Cosine Similarity'
            Title for the plot.
        cmap : str, default='coolwarm'
            Colormap for the similarity matrix.
        ax : matplotlib.axes.Axes, optional
            Existing axes to plot on.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default=300
            DPI for saved figure.

        Examples
        --------
        >>> groups = pd.Series(['A', 'A', 'B', 'B'])
        >>> affinity_matrix.plot_similarity_matrix(groups, title="Sample Similarities")
        """
        group_cmap = _resolve_group_cmap(groups, group_cmap)
        if ax is None:
            fig = plt.figure(figsize=figsize)
            gs = fig.add_gridspec(
                2,
                3,
                width_ratios=[40, 1, 4],
                height_ratios=[40, 1],
                wspace=0.02,
                hspace=0.02,
            )
            ax_heatmap = fig.add_subplot(gs[0, 0])
            ax_colorbar = fig.add_subplot(gs[0, 1])
            ax_groupbar = fig.add_subplot(gs[1, 0])
        else:
            gs = ax.get_gridspec()
            ax_heatmap, ax_colorbar, ax_groupbar = ax

        sns.heatmap(
            self,
            ax=ax_heatmap,
            cbar=True,
            cmap=cmap,
            alpha=0.8,
            cbar_ax=ax_colorbar,
            yticklabels=False,
            vmin=-1,
            vmax=1,
        )

        ax_heatmap.set_xticks([])
        ax_heatmap.set_xlabel("")

        sns.heatmap(
            self.values[0].reshape((1, len(self.columns))),
            ax=ax_groupbar,
            cbar=False,
            alpha=0,
        )

        aligned_groups = pd.Series(self._group_values(groups), index=self.index)
        color = aligned_groups.map(group_cmap).values
        for i, c in enumerate(color):
            ax_groupbar.add_patch(
                Rectangle(
                    (i, 0),
                    1,
                    1,  # (x, y), width, height
                    fill=True,
                    facecolor=c,
                    edgecolor="white",
                    lw=0.1,
                )
            )

        ax_groupbar.set_xticks([])
        ax_groupbar.set_yticks([])

        ax_heatmap.set_title(title, fontsize=20)
        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        if ax is None:
            plt.show()

    def compare_group_pairs(
        self, groups: pd.Series, pair1: tuple[str, str], pair2: tuple[str, str]
    ) -> tuple[float, float]:
        """
        Deprecated compatibility wrapper for the permutation test.

        Parameters
        ----------
        groups : pd.Series
            Group labels for each sample.
        pair1 : tuple of str
            First group pair to compare (group1, group2).
        pair2 : tuple of str
            Second group pair to compare (group1, group2).

        Returns
        -------
        stat : float
            Difference in mean similarity (pair1 minus pair2).
        p_value : float
            P-value of the test.

        Examples
        --------
        >>> stat, p = affinity_matrix.compare_group_pairs(
        ...     groups, ('A', 'B'), ('A', 'C')
        ... )
        """
        warn_deprecated(
            "SimilarityMatrix.compare_group_pairs()",
            "SimilarityMatrix.paired_similarity_permutation_test()",
        )
        return self.paired_similarity_permutation_test(groups, pair1, pair2)

    def to_edges_dataframe(
        self, label: str, freq_threshold: float = 0.1
    ) -> pd.DataFrame:
        """
        Convert affinity matrix to edge list format for network analysis.

        Parameters
        ----------
        label : str
            Label to assign to all edges.
        freq_threshold : float, default=0.1
            Minimum frequency threshold for edge inclusion.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: source, target, frequency, label.
            Self-loops are removed.

        Examples
        --------
        >>> edges_df = affinity_matrix.to_edges_dataframe('similarity', 0.2)
        """
        if self.shape[0] != self.shape[1] or not self.index.equals(self.columns):
            raise ValueError("Pairwise matrix must have matching square axes")
        row_positions, column_positions = np.triu_indices(len(self), k=1)
        labels = self.index.to_numpy()
        frequencies = self.to_numpy()[row_positions, column_positions]
        keep = frequencies >= freq_threshold
        return pd.DataFrame(
            {
                "source": labels[row_positions[keep]],
                "target": labels[column_positions[keep]],
                "frequency": frequencies[keep],
                "label": label,
            }
        )

    def to_networkx_graph(
        self, label: str, freq_threshold: float = 0.1
    ) -> nx.MultiGraph:
        """
        Convert affinity matrix to NetworkX graph for network analysis.

        Parameters
        ----------
        label : str
            Label to assign to all edges.
        freq_threshold : float, default=0.1
            Minimum frequency threshold for edge inclusion.

        Returns
        -------
        nx.MultiGraph
            NetworkX graph with frequency and label as edge attributes.

        Examples
        --------
        >>> graph = affinity_matrix.to_networkx_graph('similarity', 0.2)
        >>> print(f"Graph has {graph.number_of_nodes()} nodes")
        """
        edges_dataframe = self.to_edges_dataframe(label, freq_threshold)
        graph = nx.from_pandas_edgelist(
            edges_dataframe,
            source="source",
            target="target",
            edge_attr=["frequency", "label"],
            create_using=nx.MultiGraph(),
        )
        return graph

    @staticmethod
    def plot_permutation_distribution(
        permutation_list: list[pd.DataFrame],
        true_result_df: pd.DataFrame,
        group1: str,
        group2: str,
        figsize: tuple[int, int] = (6, 4),
        save_path: str | None = None,
        dpi: int = 300,
    ) -> None:
        """
        Plot the distribution of permuted values vs. the true observed value.

        Parameters
        ----------
        permutation_list : list of pd.DataFrame
            List of permuted affinity matrices.
        true_result_df : pd.DataFrame
            True observed affinity matrix.
        group1 : str
            First group name.
        group2 : str
            Second group name.
        figsize : tuple of int, default=(6, 4)
            Figure size as (width, height).
        save_path : str, optional
            Path to save the figure.
        dpi : int, default=300
            DPI for saved figure.

        Examples
        --------
        >>> AffinityMatrix.plot_permutation_distribution(
        ...     perm_list, true_matrix, 'A', 'B'
        ... )
        """
        # Extract similarity values from all permutations
        permuted_values = []
        for p in permutation_list:
            val = p.loc[group1, group2]
            # Simple conversion to float
            try:
                permuted_values.append(float(val))
            except (TypeError, ValueError):
                # Handle complex scalars by taking real part
                permuted_values.append(float(np.real(val)))

        true_val = true_result_df.loc[group1, group2]
        try:
            true_value = float(true_val)
        except (TypeError, ValueError):
            true_value = float(np.real(true_val))

        plt.figure(figsize=figsize)
        # Convert to numpy array to ensure compatibility
        values_array = np.array(permuted_values, dtype=float)
        if sns is not None:
            sns.histplot(
                data=values_array, bins=30, kde=True, color="skyblue", edgecolor="white"
            )
        else:
            plt.hist(
                values_array, bins=30, color="skyblue", edgecolor="white", alpha=0.7
            )
        plt.axvline(
            true_value,
            color="red",
            linestyle="--",
            label=f"True similarity = {true_value:.2f}",
        )
        plt.title(f"Permutation Distribution: {group1} vs {group2}")
        plt.xlabel("Similarity Score")
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        plt.show()

    def plot_similarity(
        self,
        groups: pd.Series,
        figsize: tuple[int, int] = (20, 20),
        group_cmap: dict[str, str] | None = None,
        title: str | None = None,
        cmap: str = "coolwarm",
        ax: tuple[Any, Any, Any] | None = None,
        save_path: str | None = None,
        dpi: int = 300,
        title_fontsize: int = 20,
    ) -> None:
        """
        Plot the similarity matrix with a group-color annotation bar.

        Parameters
        ----------
        groups : pd.Series
            Group label for each sample.
        figsize : tuple of int, default=(20, 20)
            Figure size as ``(width, height)``.
        group_cmap : dict of str to str, optional
            Color overrides for groups. Unspecified groups receive colors from
            a categorical palette.
        title : str, optional
            Title displayed above the heatmap.
        cmap : str, default='coolwarm'
            Colormap for the similarity heatmap.
        ax : tuple of matplotlib.axes.Axes, optional
            Pre-existing axes as ``(ax_heatmap, ax_colorbar, ax_groupbar)``.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default=300
            Resolution for the saved figure.
        title_fontsize : int, default=20
            Font size for the title.
        """
        group_cmap = _resolve_group_cmap(groups, group_cmap)
        if ax is None:
            fig = plt.figure(figsize=figsize)
            gs = fig.add_gridspec(
                2,
                3,
                width_ratios=[40, 1, 4],
                height_ratios=[40, 1],
                wspace=0.02,
                hspace=0.02,
            )
            ax_heatmap = fig.add_subplot(gs[0, 0])
            ax_colorbar = fig.add_subplot(gs[0, 1])
            ax_groupbar = fig.add_subplot(gs[1, 0])
        elif isinstance(ax, tuple) and len(ax) == 3:
            ax_heatmap, ax_colorbar, ax_groupbar = ax
        else:
            raise ValueError(
                "If ax is provided, it must be a tuple of (ax_heatmap, ax_colorbar, ax_groupbar)"
            )

        sns.heatmap(
            self,
            ax=ax_heatmap,
            cbar=True,
            cmap=cmap,
            alpha=0.8,
            cbar_ax=ax_colorbar,
            yticklabels=False,
            vmin=-1,
            vmax=1,
        )

        ax_heatmap.set_xticks([])
        ax_heatmap.set_xlabel("")

        sns.heatmap(
            self.values[0].reshape((1, len(self.columns))),
            ax=ax_groupbar,
            cbar=False,
            alpha=0,
        )

        aligned_groups = pd.Series(self._group_values(groups), index=self.index)
        color = aligned_groups.map(group_cmap).values
        for i, c in enumerate(color):
            ax_groupbar.add_patch(
                Rectangle(
                    (i, 0),
                    1,
                    1,  # (x, y), width, height
                    fill=True,
                    facecolor=c,
                    edgecolor="white",
                    lw=0.1,
                    alpha=0.4,
                )
            )

        ax_groupbar.set_xticks([])
        ax_groupbar.set_yticks([])
        # Save figure if save_path is specified
        if title:
            ax_heatmap.set_title(title, fontsize=title_fontsize)

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        if ax is None:
            plt.show()

    @staticmethod
    def plot_heatmap(
        result_df: pd.DataFrame,
        title: str,
        cmap: str = "Blues",
        tick_size: int = 14,
        fontsize: int = 14,
        annot_size: int = 14,
        mask_lower_triangle: bool = True,
        ax: Any | None = None,
        save_path: str | None = None,
        dpi: int = 300,
        show_only_x_ticks: bool = False,
        annot: bool = True,
    ) -> None:
        """
        Plot a heatmap of a group similarity or p-value matrix.

        Parameters
        ----------
        result_df : pd.DataFrame
            Square matrix to visualize.
        title : str
            Title for the heatmap.
        cmap : str, default='Blues'
            Colormap for the heatmap.
        tick_size : int, default=14
            Font size for tick labels.
        fontsize : int, default=14
            Font size for the title.
        annot_size : int, default=14
            Font size for cell annotations.
        mask_lower_triangle : bool, default=True
            Whether to mask the lower triangle.
        ax : matplotlib.axes.Axes, optional
            Existing axes to plot on.
        save_path : str, optional
            Path to save the figure.
        dpi : int, default=300
            Resolution for the saved figure.
        show_only_x_ticks : bool, default=False
            If ``True``, hide y-axis tick labels.
        annot : bool, default=True
            Whether to annotate cells with numeric values.
        """
        result_df = result_df.astype(float)
        base_mask = result_df.isna()

        # Build lower triangular mask
        if mask_lower_triangle:
            lower_triangle_mask = np.tril(np.ones(result_df.shape), -1).astype(bool)
            combined_mask = base_mask | pd.DataFrame(
                lower_triangle_mask, index=result_df.index, columns=result_df.columns
            )
        else:
            combined_mask = base_mask

        # Draw the heatmap
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            result_df,
            cmap=cmap,
            mask=combined_mask,
            annot=annot,
            fmt=".2f",
            annot_kws={"size": annot_size},
            ax=ax,
        )

        if show_only_x_ticks:
            # Disable y-axis tick marks and labels
            ax.set_yticks([])  # remove tick marks
            ax.tick_params(
                axis="y", which="both", left=False, right=False, labelleft=False
            )

            # Keep x-axis labels, remove top tick marks
            ax.tick_params(
                axis="x", which="both", bottom=True, top=False, labelbottom=True
            )
            ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_size)
        else:
            ax.tick_params(
                axis="both", which="both", top=False, right=False
            )  # disable top/right ticks
            ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_size)
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=tick_size)

        ax.set_title(title, fontsize=fontsize)

        # Save figure if save_path is specified
        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        if ax is None:
            plt.show()

    @staticmethod
    def analyze_similarity(
        table: Any,
        groups: pd.Series | np.ndarray,
        group_order: np.ndarray | list[str],
        method: str,
        title: str | None = None,
        layout: str = "grid",
        similarity_cmap: str = "coolwarm",
        group_cmap: dict[str, str] | None = None,
        group_avg_cmap: str = "Blues",
        group_pvalues_cmap: str = "Reds_r",
        save_dir: str | None = "./figures/Similarity",
        dpi: int = 300,
        file_format: str = "tiff",
        heatmap_show_only_x_ticks: bool = False,
        heatmap_annot: bool = True,
        utest_group_pairs: list[tuple[str, str]] | None = None,
        annot_size: int = 14,
        n_permutations: int = 1000,
        random_state: int | None = None,
    ) -> dict[str, Any]:
        """
        Run a full similarity analysis pipeline and produce a composite figure.

        Computes the similarity matrix from *table*, calculates group-level
        means and permutation p-values, optionally compares two specified
        group-pair means with a label-permutation test, and saves a multi-panel
        figure.

        Parameters
        ----------
        table : object
            Data table with a ``compute_similarity(method=...)`` method and a
            ``sample_metadata`` attribute.
        groups : pd.Series or np.ndarray
            Group label for each sample.
        group_order : array-like of str
            Ordered list of unique group labels.
        method : str
            Similarity method passed to ``table.compute_similarity``.
        title : str, optional
            Title for the figure; also used to derive the output filename.
        layout : {'grid', 'horizontal'}, default='grid'
            Panel arrangement of the composite figure.
        similarity_cmap : str, default='coolwarm'
            Colormap for the full similarity matrix.
        group_cmap : dict of str to str, optional
            Color overrides for the annotation bar. Remaining groups receive
            colors from a categorical palette.
        group_avg_cmap : str, default='Blues'
            Colormap for the group-mean similarity heatmap.
        group_pvalues_cmap : str, default='Reds_r'
            Colormap for the permutation p-value heatmap.
        save_dir : str, default='./figures/Similarity'
            Directory to save the figure.
        dpi : int, default=300
            Resolution for the saved figure.
        file_format : str, default='tiff'
            Output image format (e.g., ``'tiff'``, ``'png'``).
        heatmap_show_only_x_ticks : bool, default=False
            If ``True``, hide y-axis tick labels on group heatmaps.
        heatmap_annot : bool, default=True
            Whether to annotate group heatmap cells.
        utest_group_pairs : list of tuple of str, optional
            Exactly two group pairs for a label-permutation comparison. No
            pairwise comparison is run by default.
        annot_size : int, default=14
            Font size for heatmap annotations.
        n_permutations : int, default=1000
            Number of label permutations for group-level tests.
        random_state : int, optional
            Random seed for reproducible permutation tests.

        Returns
        -------
        dict
            Dictionary with keys ``'similarity_matrix'``,
            ``'group_similarity'``, ``'pval_matrix'``,
            ``'pairwise_utest_p'``, ``'pair1'``, and ``'pair2'``.
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        # Ensure title is not None to avoid errors when calling replace()
        if title is None:
            title = "Untitled"
        filename_base = title.replace(" ", "_")

        similarity_matrix = table.compute_similarity(method=method)
        groups = pd.Series(
            similarity_matrix._group_values(groups), index=similarity_matrix.index
        )
        group_cmap = _resolve_group_cmap(groups, group_cmap)
        true_group_similarity = similarity_matrix.get_mean_group_similarity(
            groups, group_order=group_order
        )
        permutated_group_similarities = similarity_matrix.generate_permutation_list(
            groups,
            group_order=group_order,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        group_pvalues_df = SimilarityMatrix.calculate_group_similarity_pvalues(
            true_group_similarity,
            permutated_group_similarities,
            group_order=group_order,
        )

        # ---- Build Figure and Layout
        if layout == "grid":
            # 4x4 grid layout
            fig = plt.figure(figsize=(20, 12))
            gs = gridspec.GridSpec(
                4,
                4,
                width_ratios=[15, 1, 1, 9],
                height_ratios=[15, 2, 14, 1],
                wspace=0.06,
                hspace=0.04,
            )
            # Left: Similarity + colorbar + groupbar
            ax_similarity = fig.add_subplot(gs[0:3, 0])
            ax_colorbar = fig.add_subplot(gs[0:3, 1])
            ax_groupbar = fig.add_subplot(gs[3, 0])
            # Top-right: Group Mean
            ax_group_mean = fig.add_subplot(gs[0, 3])
            # Bottom-right: P-values
            ax_group_pval = fig.add_subplot(gs[2:4, 3])

        elif layout == "horizontal":
            # Left-to-right layout
            fig = plt.figure(figsize=(20, 6))
            outer = gridspec.GridSpec(
                1, 3, width_ratios=[1.1, 1, 1], wspace=0.18, hspace=0.0
            )

            left_gs = outer[0].subgridspec(
                2,
                2,
                width_ratios=[19, 1],  # main plot + vertical colorbar
                height_ratios=[19, 1],  # matrix row + groupbar row
                hspace=0.04,
                wspace=0.04,
            )
            ax_similarity = fig.add_subplot(left_gs[0, 0])
            ax_colorbar = fig.add_subplot(left_gs[0, 1])
            ax_groupbar = fig.add_subplot(left_gs[1, 0])

            ax_group_mean = fig.add_subplot(outer[1])
            ax_group_pval = fig.add_subplot(outer[2])

        else:
            raise ValueError("layout must be 'grid' or 'horizontal'")

        # ---- Similarity matrix plot
        similarity_matrix.plot_similarity(
            groups,
            group_cmap=group_cmap,
            cmap=similarity_cmap,
            title=f"{title}",
            ax=(ax_similarity, ax_colorbar, ax_groupbar),
            title_fontsize=14,
            # save_path=os.path.join(save_dir, filename_base + "_matrix.png"),
        )

        # ---- Right top: group mean similarity
        SimilarityMatrix.plot_heatmap(
            true_group_similarity,
            title="Group Mean Similarity",
            cmap=group_avg_cmap,
            mask_lower_triangle=True,
            ax=ax_group_mean,
            show_only_x_ticks=heatmap_show_only_x_ticks,
            annot=heatmap_annot,
            annot_size=annot_size,
            # save_path=os.path.join(save_dir, f"{filename_base}_{'_'.join(title)}.png"),
        )

        # ---- Right bottom: permutation P-values
        SimilarityMatrix.plot_heatmap(
            group_pvalues_df,
            title="Group Similarity P-values",
            cmap=group_pvalues_cmap,
            mask_lower_triangle=True,
            ax=ax_group_pval,
            show_only_x_ticks=heatmap_show_only_x_ticks,
            annot=heatmap_annot,
            annot_size=annot_size,
            # save_path=os.path.join(save_dir, f"{filename_base}_{'_'.join(title)}.png"),
        )

        # utest for pairwise group comparisons
        stat = p = None
        pair1_subset = pair2_subset = None
        if utest_group_pairs is not None:
            if len(utest_group_pairs) != 2:
                raise ValueError("utest_group_pairs must contain exactly two pairs")
            stat, p = similarity_matrix.paired_similarity_permutation_test(
                groups=groups,
                pair1=utest_group_pairs[0],
                pair2=utest_group_pairs[1],
                n_permutations=n_permutations,
                random_state=random_state,
            )
            print(
                f"{title}: {utest_group_pairs[0]} vs {utest_group_pairs[1]} P-value: {p}"
            )
            pair1_subset, pair2_subset = similarity_matrix.get_pairs_subset(
                groups, utest_group_pairs[0], utest_group_pairs[1]
            )

        # ---- Save / display
        pil_kwargs = {"compression": "tiff_lzw"} if file_format == "tiff" else {}
        if save_dir:
            plt.savefig(
                os.path.join(save_dir, filename_base + "." + file_format),
                bbox_inches="tight",
                dpi=dpi,
                format=file_format,
                pil_kwargs=pil_kwargs,
            )
        else:
            plt.show()
        plt.close(fig)

        return {
            "similarity_matrix": similarity_matrix,
            "group_similarity": true_group_similarity,
            "pval_matrix": group_pvalues_df,
            "pairwise_utest_p": p,
            "pair1": pair1_subset,
            "pair2": pair2_subset,
        }

    def get_pairs_subset(
        self,
        groups: pd.Series | np.ndarray,
        pair1: tuple[str, str],
        pair2: tuple[str, str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Extract similarity sub-matrices for two group pairs.

        Parameters
        ----------
        groups : pd.Series or np.ndarray
            Group label for each sample.
        pair1 : tuple of str
            First group pair ``(group_a, group_b)``.
        pair2 : tuple of str
            Second group pair ``(group_a, group_b)``.

        Returns
        -------
        pair1_subset : pd.DataFrame
            Sub-matrix of similarities between the groups in *pair1*.
        pair2_subset : pd.DataFrame
            Sub-matrix of similarities between the groups in *pair2*.
        """
        groups = self._group_values(groups)
        pair1_indices1, pair1_indices2 = (
            np.where(groups == pair1[0])[0],
            np.where(groups == pair1[1])[0],
        )
        pair2_indices1, pair2_indices2 = (
            np.where(groups == pair2[0])[0],
            np.where(groups == pair2[1])[0],
        )

        pair1_subset = self.iloc[pair1_indices1, pair1_indices2]
        pair2_subset = self.iloc[pair2_indices1, pair2_indices2]
        return pair1_subset, pair2_subset

    def paired_similarity_utest(
        self,
        groups: pd.Series | np.ndarray,
        pair1: tuple[str, str],
        pair2: tuple[str, str],
    ) -> tuple[float, float]:
        """
        Deprecated compatibility wrapper for the permutation test.

        Pairwise similarities sharing samples are not independent, so a
        Mann-Whitney U test is invalid here. This method now delegates to
        :meth:`paired_similarity_permutation_test`.

        Parameters
        ----------
        groups : pd.Series or np.ndarray
            Group label for each sample.
        pair1 : tuple of str
            First group pair ``(group_a, group_b)``.
        pair2 : tuple of str
            Second group pair ``(group_a, group_b)``.

        Returns
        -------
        stat : float
            Difference in mean similarity (pair1 minus pair2).
        p : float
            Two-sided p-value.
        """
        warn_deprecated(
            "SimilarityMatrix.paired_similarity_utest()",
            "SimilarityMatrix.paired_similarity_permutation_test()",
        )
        return self.paired_similarity_permutation_test(groups, pair1, pair2)

    def paired_similarity_permutation_test(
        self,
        groups: pd.Series | np.ndarray,
        pair1: tuple[str, str],
        pair2: tuple[str, str],
        n_permutations: int = 1000,
        random_state: int | None = None,
    ) -> tuple[float, float]:
        """Compare two group-pair mean similarities via restricted label permutation.

        Null hypothesis and permutation scheme:

        - **Shared-anchor between-group comparison**, e.g. ``('A', 'B')`` vs
          ``('A', 'C')`` where both pairs are between-group and share one anchor
          ``A``: tests whether groups ``B`` and ``C`` are equally similar to
          ``A``. Samples in the anchor group ``A`` and in any unrelated groups
          are held fixed; only labels among ``B`` and ``C`` are permuted.
        - **All other comparisons** (within-vs-within such as ``('A', 'A')`` vs
          ``('B', 'B')``, within-vs-between such as ``('A', 'A')`` vs
          ``('A', 'B')``, or disjoint pairs such as ``('A', 'B')`` vs
          ``('C', 'D')``): permutes only samples belonging to the groups named
          in ``pair1`` and ``pair2``; unrelated groups are held fixed.

        Parameters
        ----------
        groups : pd.Series or np.ndarray
            Group label for each sample.
        pair1 : tuple of str
            First group pair ``(g1, g2)``.
        pair2 : tuple of str
            Second group pair ``(g3, g4)``.
        n_permutations : int, default 1000
            Number of random label permutations.
        random_state : int, optional
            Random seed for reproducibility.

        Returns
        -------
        tuple of (float, float)
            Observed difference ``mean(pair1) - mean(pair2)`` and two-sided
            permutation p-value ``(extreme + 1) / (n_permutations + 1)``.
        """
        if n_permutations < 1:
            raise ValueError("n_permutations must be at least 1")
        group_values = self._group_values(groups)

        def difference(labels: np.ndarray) -> float:
            pair1_values = self.get_pair_values(labels, pair1)
            pair2_values = self.get_pair_values(labels, pair2)
            if not pair1_values.size or not pair2_values.size:
                raise ValueError("Each group pair must contain at least one value")
            return float(pair1_values.mean() - pair2_values.mean())

        observed = difference(group_values)

        involved_groups = set(pair1) | set(pair2)
        shared_groups = set(pair1) & set(pair2)
        if pair1[0] != pair1[1] and pair2[0] != pair2[1] and len(shared_groups) == 1:
            # Shared-anchor comparison (A, B) vs (A, C): hold anchor A and any
            # unrelated groups fixed; exchange labels only between B and C.
            permutable_groups = involved_groups - shared_groups
        else:
            # Permute only samples in the involved groups; keep unrelated groups fixed.
            permutable_groups = involved_groups

        perm_indices = np.flatnonzero(np.isin(group_values, list(permutable_groups)))
        perm_subset = group_values[perm_indices]

        rng = np.random.default_rng(random_state)
        permuted = np.empty(n_permutations, dtype=float)
        for i in range(n_permutations):
            shuffled_labels = group_values.copy()
            shuffled_labels[perm_indices] = rng.permutation(perm_subset)
            permuted[i] = difference(shuffled_labels)

        p_value = (np.count_nonzero(np.abs(permuted) >= abs(observed)) + 1) / (
            n_permutations + 1
        )
        return observed, float(p_value)
