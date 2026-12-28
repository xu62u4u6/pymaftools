"""Common WES/MAF summary plots and statistics."""

from __future__ import annotations

import os
import re
import sys
import warnings
from collections.abc import Iterable
from itertools import combinations
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm
from statsmodels.stats.multitest import multipletests

from ..core.MAF import repeated_variants, resolve_vaf
from ..core.maf_io import label_missing_classes
from ..provenance import (
    Provenance,
    attach_provenance,
    get_provenance,
    provenance_for_table,
    sample_universe,
    table_inputs,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..core.SampleManifest import SampleManifest


BASE_CHANGE_ORDER = [
    "C>A",
    "C>G",
    "C>T",
    "T>A",
    "T>C",
    "T>G",
]


def _canonical_substitution(ref, alt) -> str | float:
    """Normalize one SNV to the six pyrimidine-context substitutions."""
    comp = {"A": "T", "T": "A", "G": "C", "C": "G"}
    ref = str(ref).upper()
    alt = str(alt).upper()
    if ref not in comp or alt not in comp or ref == alt:
        return np.nan
    if ref in {"A", "G"}:
        ref, alt = comp[ref], comp[alt]
    return f"{ref}>{alt}"


def _get_sample_col(maf: pd.DataFrame) -> str:
    if "sample_ID" in maf.columns:
        return "sample_ID"
    if "Tumor_Sample_Barcode" in maf.columns:
        return "Tumor_Sample_Barcode"
    raise ValueError("MAF must contain 'sample_ID' or 'Tumor_Sample_Barcode'.")


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Required column(s) missing: {missing}.")


def mutation_burden_by_class(maf: pd.DataFrame) -> pd.DataFrame:
    """Return sample x variant-class mutation counts.

    A variant annotated to several genes counts once, in its most damaging class.
    """
    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Variant_Classification"])
    maf = maf[~repeated_variants(maf)]
    classes = label_missing_classes(maf["Variant_Classification"])
    return pd.crosstab(maf[sample_col], classes)


def top_mutated_genes(maf: pd.DataFrame, top: int = 20) -> pd.Series:
    """Return top mutated genes by unique mutated samples."""
    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Hugo_Symbol"])
    return (
        maf.drop_duplicates(["Hugo_Symbol", sample_col])
        .groupby("Hugo_Symbol")
        .size()
        .sort_values(ascending=False)
        .head(top)
    )


def summarize_titv(maf: pd.DataFrame, per_sample: bool = False) -> pd.DataFrame:
    """Return per-sample six-class substitution counts in pyrimidine context.

    A variant annotated to several genes counts once.

    Parameters
    ----------
    maf : pd.DataFrame
        MAF table.
    per_sample : bool, default False
        Append ``Ti`` (C>T and T>C), ``Tv`` (the other four classes) and
        ``TiTv`` (their ratio, ``inf`` for a sample without transversions).
    """
    sample_col = _get_sample_col(maf)
    _require_columns(
        maf, [sample_col, "Variant_Type", "Reference_Allele", "Tumor_Seq_Allele2"]
    )
    snp = maf.loc[maf["Variant_Type"].eq("SNP")]
    snp = snp[~repeated_variants(snp)].copy()

    def normalize(row):
        return _canonical_substitution(
            row["Reference_Allele"], row["Tumor_Seq_Allele2"]
        )

    snp["Base_Change"] = snp.apply(normalize, axis=1)
    counts = pd.crosstab(snp[sample_col], snp["Base_Change"])
    counts = counts.reindex(columns=BASE_CHANGE_ORDER, fill_value=0)
    if per_sample:
        transitions = counts[["C>T", "T>C"]].sum(axis=1)
        transversions = counts.sum(axis=1) - transitions
        counts["Ti"] = transitions
        counts["Tv"] = transversions
        counts["TiTv"] = transitions / transversions
    return counts


def _short_sample_labels(samples: Iterable[object]) -> list[str]:
    """Shorten sample names for tick labels without making two of them equal.

    TCGA barcodes keep the fewest leading fields (at least the patient,
    ``TCGA-05-4244``) that tell all samples apart. Other names lose the trailing
    ``-``, ``_`` or ``.`` separated fields shared by every sample.
    """
    names = [str(sample) for sample in samples]
    if len(set(names)) < 2:
        shared_suffix = ""
    else:
        shared_suffix = names[0]
        for name in names[1:]:
            while not name.endswith(shared_suffix):
                shared_suffix = shared_suffix[1:]
    if names and all(re.match(r"TCGA-\w{2}-\w{4}(-|$)", name) for name in names):
        fields = [name.split("-") for name in names]
        for n_fields in range(3, max(map(len, fields)) + 1):
            short = ["-".join(parts[:n_fields]) for parts in fields]
            if len(set(short)) == len(set(names)):
                return short
        return names
    # Cut at a separator only, and never leave an empty name.
    start = re.search(r"[-_.]", shared_suffix)
    if start is None:
        return names
    suffix = shared_suffix[start.start() :]
    short = [name.removesuffix(suffix) for name in names]
    return short if all(short) else names


def _fit_text_row(fig, texts: list) -> bool:
    """Turn a row of texts upright, or hide it, if neighbours would touch.

    The layout must be final in width. Returns whether the texts are visible.
    """
    minimum_gap = 1.5 * fig.dpi / 72
    for rotation in (0, 90):
        for text in texts:
            text.set_rotation(rotation)
        fig.draw_without_rendering()
        boxes = [text.get_window_extent() for text in texts]
        if all(b.x0 - a.x1 >= minimum_gap for a, b in zip(boxes, boxes[1:])):
            return True
    for text in texts:
        text.set_visible(False)
    return False


def _title_above(fig, ax, title: str, subtitle: str, texts: list) -> None:
    """Set a title and a smaller subtitle that clear ``texts`` above the axes."""
    from . import style

    fig.draw_without_rendering()
    axes_top = ax.get_window_extent().y1
    tops = [text.get_window_extent().y1 for text in texts if text.get_visible()]
    used = max([0.0, *(top - axes_top for top in tops)]) * 72 / fig.dpi
    ax.annotate(
        subtitle,
        (0.5, 1),
        xycoords="axes fraction",
        xytext=(0, used + 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        color=style.TEXT_COLOR,
    )
    ax.set_title(title, pad=used + 21)


def _finish_figure(fig, ax, standalone: bool, summary: dict, save_path, dpi: int):
    """Attach ``summary``, optionally save, and return the figure or the axes."""
    ax.pymaftools_summary = summary
    if standalone:
        fig.pymaftools_summary = summary
    if save_path is not None:
        from .BasePlot import BasePlot

        plot = BasePlot()
        plot.fig = fig
        plot.save(save_path, dpi=dpi)
    return fig if standalone else ax


def plot_titv(
    maf: pd.DataFrame,
    fraction: bool = True,
    figsize: tuple[float, float] = (10, 5),
    show_sample_labels: bool | None = None,
    *,
    shorten_labels: bool = True,
    ax: Axes | None = None,
    save_path: str | os.PathLike | None = None,
    dpi: int = 300,
):
    """Draw Ti/Tv six-class substitution composition per sample.

    The number above each bar is the sample's Ti/Tv ratio. The numbers are left
    out when there are too many samples to read them; the subtitle always gives
    the cohort median.

    Parameters
    ----------
    maf : pd.DataFrame
        MAF table.
    fraction : bool, default True
        Draw fractions of each sample's SNPs instead of counts.
    figsize : tuple of float, default (10, 5)
        Figure size in inches. Ignored when ``ax`` is given.
    show_sample_labels : bool, optional
        Force sample labels on or off; by default hidden for large cohorts.
    shorten_labels : bool, default True
        Drop the part of the sample names not needed to tell them apart, e.g.
        ``TCGA-05-4244-01A-01D-1105-08`` becomes ``TCGA-05-4244``. Full names
        stay in ``pymaftools_summary``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    save_path : str or os.PathLike, optional
        Also save the figure to this file.
    dpi : int, default 300
        Resolution of the saved file.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The new figure, or ``ax`` when it was given. What was drawn is recorded
        in its ``pymaftools_summary`` attribute.
    """
    from matplotlib.patches import Patch

    from . import style
    from .ColorManager import ColorManager

    per_sample = summarize_titv(maf, per_sample=True)
    if per_sample.empty:
        raise ValueError("No SNP substitutions available for Ti/Tv plot.")
    counts = per_sample[BASE_CHANGE_ORDER]
    ratios = per_sample["TiTv"]
    plot_data = counts.div(counts.sum(axis=1), axis=0) if fraction else counts
    colors = {change: ColorManager.TITV_CMAP[change] for change in BASE_CHANGE_ORDER}

    standalone = ax is None
    if standalone:
        fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=0.16)
        style.draw_legend_cards(legend_ax, {"Base change": colors})
    else:
        fig = ax.figure
    plot_data.plot(
        kind="bar",
        stacked=True,
        width=0.9,
        color=list(colors.values()),
        ax=ax,
        legend=False,
    )
    if not standalone:
        ax.legend(
            handles=[Patch(color=color, label=name) for name, color in colors.items()],
            title="Base change",
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False,
        )
    ax.set_xlabel(f"sample (n={len(plot_data)})")
    ax.set_ylabel("Fraction" if fraction else "SNP count")
    ax.margins(x=0.01)
    heights = plot_data.sum(axis=1).to_numpy(dtype=float)
    ax.set_ylim(0, 1 if fraction else heights.max() * 1.05)
    style.style_axes(ax)
    labels = (
        _short_sample_labels(plot_data.index)
        if shorten_labels
        else [str(sample) for sample in plot_data.index]
    )
    style.apply_sample_xticklabels(ax, labels, show=show_sample_labels)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")

    ratio_texts = []
    if len(ratios) <= style.SAMPLE_LABEL_LIMIT:
        ratio_texts = [
            ax.annotate(
                "\u221e" if np.isinf(ratio) else f"{ratio:.2f}",
                (position, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=style.TEXT_COLOR,
            )
            for position, (height, ratio) in enumerate(zip(heights, ratios))
        ]
    if standalone:
        fig.tight_layout()
    ratios_drawn = bool(ratio_texts) and _fit_text_row(fig, ratio_texts)
    median_ratio = float(ratios.median())
    subtitle = f"median Ti/Tv = {median_ratio:.2f}"
    if ratios_drawn:
        subtitle = f"Ti/Tv above each bar; {subtitle}"
    _title_above(
        fig, ax, "Transition / Transversion Composition", subtitle, ratio_texts
    )
    if standalone:
        fig.tight_layout()

    without_tv = int(np.isinf(ratios).sum())
    n_snps = counts.sum(axis=1)
    notes = []
    if without_tv:
        notes.append(f"{without_tv} sample(s) have no transversions: Ti/Tv is infinite")
    if (n_snps < 20).any():
        notes.append(
            f"{int((n_snps < 20).sum())} sample(s) have fewer than 20 SNPs; their "
            "Ti/Tv is unreliable"
        )
    summary = {
        "plot_type": "titv",
        "fraction": fraction,
        "n_samples": int(len(counts)),
        "samples": [str(sample) for sample in counts.index],
        "sample_labels": labels,
        "n_snps": {str(sample): int(n) for sample, n in n_snps.items()},
        "titv_ratio": {str(sample): float(r) for sample, r in ratios.items()},
        "median_titv_ratio": median_ratio,
        "ratio_labels_drawn": ratios_drawn,
        "base_change_counts": {
            change: int(total) for change, total in counts.sum().items()
        },
        "warnings": notes,
    }
    return _finish_figure(fig, ax, standalone, summary, save_path, dpi)


def _chrom_sort_key(chrom) -> tuple[int, str]:
    label = str(chrom).replace("chr", "").replace("CHR", "")
    if label.isdigit():
        return (int(label), "")
    special = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return (special.get(label.upper(), 99), label)


KATAEGIS_COLUMNS = [
    "cluster_id",
    "sample",
    "chrom",
    "start",
    "end",
    "span_bp",
    "n_mutations",
    "mean_inter_mutation_distance",
    "median_inter_mutation_distance",
    "dominant_substitution",
    "c_to_t_g_fraction",
    "apobec_like",
    "genes",
]


def _find_kataegis_intervals(
    positions: np.ndarray,
    *,
    min_mutations: int,
    max_mean_distance: float,
) -> list[tuple[int, int]]:
    """Return ``(start_idx, end_idx)`` inclusive index ranges of kataegis clusters."""
    n = len(positions)
    if n < min_mutations:
        return []
    window_span_limit = max_mean_distance * (min_mutations - 1)
    qualifying: list[tuple[int, int]] = []
    for start_idx in range(0, n - min_mutations + 1):
        end_idx = start_idx + min_mutations - 1
        if float(positions[end_idx] - positions[start_idx]) <= window_span_limit:
            if qualifying and start_idx <= qualifying[-1][1]:
                qualifying[-1] = (qualifying[-1][0], max(qualifying[-1][1], end_idx))
            else:
                qualifying.append((start_idx, end_idx))

    clusters: list[tuple[int, int]] = []
    for start_idx, end_idx in qualifying:
        # Trim outlying flanking mutations pulled into an edge window by a dense core.
        while (
            end_idx - start_idx + 1 > min_mutations
            and float(positions[start_idx + 1] - positions[start_idx])
            > max_mean_distance
        ):
            start_idx += 1
        while (
            end_idx - start_idx + 1 > min_mutations
            and float(positions[end_idx] - positions[end_idx - 1]) > max_mean_distance
        ):
            end_idx -= 1
        count = end_idx - start_idx + 1
        if count < min_mutations:
            continue
        mean_dist = float(positions[end_idx] - positions[start_idx]) / (count - 1)
        if mean_dist <= max_mean_distance:
            clusters.append((start_idx, end_idx))
    return clusters


def detect_kataegis(
    maf: pd.DataFrame,
    *,
    sample: str | None = None,
    min_mutations: int = 6,
    max_mean_distance: float = 1000.0,
    snv_only: bool = True,
) -> pd.DataFrame:
    """Detect localized hypermutation (kataegis) clusters in a MAF event table.

    A kataegis focus is defined as a contiguous run of at least
    ``min_mutations`` variants on the same chromosome with mean inter-mutation
    distance ``<= max_mean_distance`` bp (standard cancer-genomics default:
    ``>= 6`` mutations, mean distance ``<= 1,000`` bp). Flanking steps larger
    than ``max_mean_distance`` are trimmed so distant unrelated variants are
    not absorbed into a dense core.

    A variant annotated to several genes is one variant: its rows would
    otherwise be 0 bp apart and could form a cluster by themselves. All its
    genes are listed in the ``genes`` column.

    Parameters
    ----------
    maf : pandas.DataFrame
        MAF event table.
    sample : str, optional
        Restrict detection to a single sample. When ``None``, evaluates every
        sample in ``maf``.
    min_mutations : int, default 6
        Minimum consecutive variants required to call a kataegis cluster
        (must be ``>= 2``).
    max_mean_distance : float, default 1000.0
        Maximum mean inter-mutation distance in base pairs (must be ``> 0``).
    snv_only : bool, default True
        Restrict to SNPs (``Variant_Type == "SNP"``) matching canonical
        kataegis detection. Set ``False`` to include all variant types.

    Returns
    -------
    pandas.DataFrame
        Detected kataegis clusters (empty DataFrame with canonical columns when
        none are found), with provenance recorded in ``attrs`` (readable via
        :func:`pymaftools.provenance.get_provenance`).
    """
    if (
        isinstance(min_mutations, bool)
        or not isinstance(min_mutations, (int, np.integer))
        or int(min_mutations) < 2
    ):
        raise ValueError(
            f"min_mutations must be an integer >= 2; got {min_mutations!r}."
        )
    min_mutations = int(min_mutations)
    if (
        isinstance(max_mean_distance, bool)
        or not isinstance(max_mean_distance, (int, float, np.integer, np.floating))
        or not np.isfinite(max_mean_distance)
        or float(max_mean_distance) <= 0
    ):
        raise ValueError(
            "max_mean_distance must be a positive finite number; "
            f"got {max_mean_distance!r}."
        )
    max_mean_distance = float(max_mean_distance)

    sample_col = _get_sample_col(maf)
    required = [sample_col, "Chromosome", "Start_Position"]
    if snv_only:
        required.append("Variant_Type")
    _require_columns(maf, required)

    data = maf.copy()
    all_samples = data[sample_col].dropna().astype(str).unique().tolist()
    if sample is not None:
        sample = str(sample)
        if sample not in set(all_samples):
            raise ValueError(
                f"Sample {sample!r} not found in MAF. Available samples: "
                f"{all_samples[:10]}."
            )
        data = data.loc[data[sample_col].astype(str).eq(sample)].copy()
        evaluated_samples = [sample]
    else:
        evaluated_samples = all_samples

    if snv_only:
        data = data.loc[data["Variant_Type"].eq("SNP")].copy()

    data["Start_Position"] = pd.to_numeric(data["Start_Position"], errors="coerce")
    data = data.dropna(subset=[sample_col, "Chromosome", "Start_Position"])
    data["_repeated"] = repeated_variants(data)

    has_alleles = {"Reference_Allele", "Tumor_Seq_Allele2"}.issubset(data.columns)
    if has_alleles and not data.empty:
        data["_sub"] = data.apply(
            lambda row: _canonical_substitution(
                row["Reference_Allele"], row["Tumor_Seq_Allele2"]
            ),
            axis=1,
        )
    has_gene = "Hugo_Symbol" in data.columns

    rows: list[dict] = []
    if not data.empty:
        data["_sample_str"] = data[sample_col].astype(str)
        data["_chrom_order"] = data["Chromosome"].map(lambda c: _chrom_sort_key(c)[0])
        data["_chrom_label"] = data["Chromosome"].map(lambda c: _chrom_sort_key(c)[1])
        data = data.sort_values(
            ["_sample_str", "_chrom_order", "_chrom_label", "Start_Position"],
            kind="mergesort",
        )
        cluster_idx = 0
        for (sample_id, chrom), annotations in data.groupby(
            ["_sample_str", "Chromosome"], sort=False
        ):
            grp = annotations[~annotations["_repeated"]]
            positions = grp["Start_Position"].to_numpy(dtype=np.int64)
            intervals = _find_kataegis_intervals(
                positions,
                min_mutations=min_mutations,
                max_mean_distance=max_mean_distance,
            )
            for s_i, e_i in intervals:
                cluster_idx += 1
                sub_grp = grp.iloc[s_i : e_i + 1]
                pos_slice = positions[s_i : e_i + 1]
                diffs = np.diff(pos_slice).astype(float)
                span_bp = int(pos_slice[-1] - pos_slice[0])
                n_mut = int(len(pos_slice))
                mean_dist = float(span_bp) / (n_mut - 1)
                median_dist = float(np.median(diffs))

                dominant_sub = None
                c_to_t_g_fraction = np.nan
                apobec_like = False
                if has_alleles:
                    subs = sub_grp["_sub"].dropna()
                    if not subs.empty:
                        counts = subs.value_counts()
                        dominant_sub = str(counts.index[0])
                        c_to_t_g_fraction = float(subs.isin(["C>T", "C>G"]).mean())
                        apobec_like = bool(c_to_t_g_fraction >= 0.75)

                genes_str = ""
                if has_gene:
                    in_cluster = annotations["Start_Position"].between(
                        pos_slice[0], pos_slice[-1]
                    )
                    genes = [
                        str(g)
                        for g in pd.unique(
                            annotations.loc[in_cluster, "Hugo_Symbol"].dropna()
                        )
                        if str(g).strip()
                    ]
                    genes_str = ",".join(genes)

                rows.append(
                    {
                        "cluster_id": f"K{cluster_idx}",
                        "sample": str(sample_id),
                        "chrom": str(chrom),
                        "start": int(pos_slice[0]),
                        "end": int(pos_slice[-1]),
                        "span_bp": span_bp,
                        "n_mutations": n_mut,
                        "mean_inter_mutation_distance": mean_dist,
                        "median_inter_mutation_distance": median_dist,
                        "dominant_substitution": dominant_sub,
                        "c_to_t_g_fraction": c_to_t_g_fraction,
                        "apobec_like": apobec_like,
                        "genes": genes_str,
                    }
                )

    result = pd.DataFrame(rows, columns=KATAEGIS_COLUMNS)
    provenance = Provenance(
        analysis="detect_kataegis",
        parameters={
            "sample": sample,
            "min_mutations": min_mutations,
            "max_mean_distance": max_mean_distance,
            "snv_only": snv_only,
        },
        inputs=table_inputs(maf),
        sample_universe=sample_universe(evaluated_samples, source="maf"),
    )
    return attach_provenance(result, provenance)


def _stagger_xticklabels(fig, ax) -> None:
    """Move x tick labels that would touch their left neighbour to a lower row.

    Label sizes are only known once rendered, so the figure layout must be final
    in width before calling this.
    """
    fig.draw_without_rendering()
    min_gap = 2.0 * fig.dpi / 72.0  # 2 pt
    row_right_edges: list[float] = []
    for tick, label in zip(ax.xaxis.get_major_ticks(), ax.get_xticklabels()):
        box = label.get_window_extent()
        row = 0
        while row < len(row_right_edges) and box.x0 < row_right_edges[row] + min_gap:
            row += 1
        if row == len(row_right_edges):
            row_right_edges.append(box.x1)
        else:
            row_right_edges[row] = box.x1
        if row:
            tick.set_pad(tick.get_pad() + row * 1.2 * label.get_fontsize())


def _wrap_text_to_width(text: str, width_points: float, fontsize: float) -> str:
    """Wrap each paragraph of ``text`` to fit approximately ``width_points``."""
    import textwrap

    max_chars = max(int(width_points / (0.58 * fontsize)), 12)
    return "\n".join(
        line
        for paragraph in text.split("\n")
        for line in (textwrap.wrap(paragraph, width=max_chars) or [""])
    )


def plot_rainfall(
    maf: pd.DataFrame,
    sample: str | None = None,
    figsize=(12, 4),
    point_size: float = 10,
    color_by: str = "substitution",
    chrom_lengths: dict | None = None,
    *,
    detect_kataegis: bool = True,
    min_mutations: int = 6,
    max_mean_distance: float = 1000.0,
    return_clusters: bool = False,
):
    """Draw inter-mutation distance across genomic coordinates.

    Designed to surface localized hypermutation (**kataegis**) clusters —
    sudden downward plumes of consecutive mutations with short inter-mutation
    distances (typically ``<= 1 kb``) and characteristic SBS-6 substitution
    enrichment (e.g. APOBEC-driven ``C>T`` / ``C>G``). A variant annotated to
    several genes is drawn once.

    Parameters
    ----------
    maf : pandas.DataFrame
        MAF event table.
    sample : str, optional
        Sample to draw. With multiple samples, defaults to the first sample.
    figsize : tuple, default (12, 4)
        Figure size.
    point_size : float, default 10
        Scatter marker area.
    color_by : {"substitution", "variant_classification"}, \
default "substitution"
        ``substitution`` plots SNPs by the six canonical pyrimidine classes;
        ``variant_classification`` preserves consequence-based colouring.
    chrom_lengths : dict, optional
        Reference chromosome lengths keyed by chromosome label (``1`` or
        ``chr1``). When provided, every plotted chromosome must be present and
        at least as long as its largest observed position.
    detect_kataegis : bool, default True
        Run :func:`detect_kataegis` on the plotted sample, draw the distance
        threshold guide line, highlight any detected kataegis clusters with
        shaded bands and labels, and report detection status in the plot title.
    min_mutations : int, default 6
        Passed to :func:`detect_kataegis` when ``detect_kataegis=True``.
    max_mean_distance : float, default 1000.0
        Passed to :func:`detect_kataegis` when ``detect_kataegis=True``.
    return_clusters : bool, default False
        When ``True``, return ``(fig, clusters_df)`` instead of only ``fig``.
        The detected table is also attached to ``fig.kataegis_clusters``.
    """
    from . import style
    from .ColorManager import ColorManager

    valid_color_modes = {"substitution", "variant_classification"}
    if color_by not in valid_color_modes:
        raise ValueError(
            f"color_by must be one of {sorted(valid_color_modes)}; got {color_by!r}."
        )
    sample_col = _get_sample_col(maf)
    required = [sample_col, "Chromosome", "Start_Position"]
    if color_by == "substitution":
        required += ["Variant_Type", "Reference_Allele", "Tumor_Seq_Allele2"]
    else:
        required += ["Variant_Classification"]
    _require_columns(maf, required)
    data = maf.copy()
    resolved_sample = sample
    if resolved_sample is not None:
        resolved_sample = str(resolved_sample)
        data = data.loc[data[sample_col].astype(str).eq(resolved_sample)].copy()
    elif data[sample_col].nunique() > 1:
        resolved_sample = str(data[sample_col].iloc[0])
        data = data.loc[data[sample_col].astype(str).eq(resolved_sample)].copy()
    elif not data.empty:
        resolved_sample = str(data[sample_col].iloc[0])
    if data.empty:
        raise ValueError("No variants available for rainfall plot.")

    if color_by == "substitution":
        data = data.loc[data["Variant_Type"].eq("SNP")]
        data = data[~repeated_variants(data)].copy()
        data["_rainfall_class"] = data.apply(
            lambda row: _canonical_substitution(
                row["Reference_Allele"], row["Tumor_Seq_Allele2"]
            ),
            axis=1,
        )
        data = data.dropna(subset=["_rainfall_class"])
        color_map = ColorManager.TITV_CMAP
        legend_title = "Substitution"
        if data.empty:
            raise ValueError(
                "No valid SNP substitutions available for rainfall plot; "
                "check Variant_Type, Reference_Allele, and Tumor_Seq_Allele2."
            )
    else:
        data = data[~repeated_variants(data)].copy()
        data["_rainfall_class"] = label_missing_classes(data["Variant_Classification"])
        color_map = ColorManager.ALL_MUTATION_CMAP
        legend_title = "Mutation"

    data["Start_Position"] = pd.to_numeric(data["Start_Position"], errors="coerce")
    data = data.dropna(subset=["Start_Position"])
    chroms = sorted(data["Chromosome"].dropna().unique(), key=_chrom_sort_key)
    reference_lengths = None
    if chrom_lengths is not None:
        reference_lengths = {
            str(chrom).lower().removeprefix("chr"): length
            for chrom, length in chrom_lengths.items()
        }
        missing = [
            str(chrom)
            for chrom in chroms
            if str(chrom).lower().removeprefix("chr") not in reference_lengths
        ]
        if missing:
            raise ValueError(
                f"chrom_lengths is missing plotted chromosome(s): {missing}."
            )
    offsets = {}
    chrom_spans: list[tuple[str, float, float]] = []
    offset = 0
    for chrom in chroms:
        offsets[chrom] = offset
        max_pos = data.loc[data["Chromosome"].eq(chrom), "Start_Position"].max()
        if reference_lengths is None:
            span = int(max_pos) + 1
        else:
            key = str(chrom).lower().removeprefix("chr")
            try:
                span = int(reference_lengths[key])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"chrom_lengths[{key!r}] must be a positive integer."
                ) from error
            if span <= 0 or span < max_pos:
                raise ValueError(
                    f"chrom_lengths[{key!r}]={span} is shorter than the largest "
                    f"observed position {int(max_pos)}."
                )
        chrom_spans.append((str(chrom), float(offset), float(offset + span)))
        offset += span
    total_span = max(float(offset), 1.0)
    n_events_before_diff = int(len(data))

    data["genomic_pos"] = data.apply(
        lambda row: offsets[row["Chromosome"]] + row["Start_Position"],
        axis=1,
    )
    data["_chrom_order"] = data["Chromosome"].map(
        lambda chrom: _chrom_sort_key(chrom)[0]
    )
    data["_chrom_label"] = data["Chromosome"].map(
        lambda chrom: _chrom_sort_key(chrom)[1]
    )
    data = data.sort_values(["_chrom_order", "_chrom_label", "Start_Position"])
    data["distance"] = data.groupby("Chromosome")["Start_Position"].diff()
    data = data.dropna(subset=["distance"])
    if data.empty:
        raise ValueError(
            "Rainfall plot requires at least two variants on one chromosome."
        )

    clusters = pd.DataFrame(columns=KATAEGIS_COLUMNS)
    if detect_kataegis:
        kataegis_finder = globals()["detect_kataegis"]
        clusters = kataegis_finder(
            maf,
            sample=resolved_sample,
            min_mutations=min_mutations,
            max_mean_distance=max_mean_distance,
            snv_only=(color_by == "substitution"),
        )

    fig_width, fig_height = float(figsize[0]), float(figsize[1])
    compact = fig_width < 8.0 or fig_height < 3.5
    legend_width = 0.18 if compact else 0.16
    fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=legend_width)

    # Subtle alternating chromosome background bands for genomic orientation.
    if len(chrom_spans) > 1:
        for idx, (_chrom_name, c_start, c_end) in enumerate(chrom_spans):
            if idx % 2 == 1:
                ax.axvspan(c_start, c_end, color="#f3f4f6", alpha=0.85, zorder=0)

    present = {}
    class_order = (
        BASE_CHANGE_ORDER
        if color_by == "substitution"
        else list(pd.unique(data["_rainfall_class"]))
    )
    for cls in class_order:
        sub = data.loc[data["_rainfall_class"].eq(cls)]
        if sub.empty:
            continue
        color = color_map.get(cls, style.MUTED)
        present[cls] = color
        ax.scatter(
            sub["genomic_pos"],
            np.log10(sub["distance"].clip(lower=1)),
            s=point_size,
            color=color,
            alpha=0.8,
            edgecolors="none",
            zorder=3,
        )

    if len(chrom_spans) > 1:
        centers = [(c_start + c_end) / 2.0 for _, c_start, c_end in chrom_spans]
        labels = [
            c_name.removeprefix("chr").removeprefix("CHR")
            for c_name, _, _ in chrom_spans
        ]
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, fontsize=7 if compact or len(labels) > 24 else 8)
        ax.set_xlabel("Chromosome", fontsize=9 if compact else None)
    else:
        ax.set_xlabel("Genomic position", fontsize=9 if compact else None)

    title_base = f"Rainfall Plot{f' - {resolved_sample}' if resolved_sample else ''}"
    title_width_pts = max((fig_width * (1.0 - legend_width) - 1.1) * 72.0, 120.0)
    if detect_kataegis:
        thresh_y = float(np.log10(max(max_mean_distance, 1.0)))
        ax.axhline(
            thresh_y,
            color="#6b7280",
            linestyle="--",
            linewidth=0.9,
            alpha=0.75,
            zorder=1,
        )
        ymin, ymax = ax.get_ylim()
        y_top = max(ymax, thresh_y + 0.6)
        if not clusters.empty:
            ax.set_ylim(min(ymin, 0.0), y_top + 0.8)
            min_band_w = total_span * 0.008
            chrom_offset_lookup = {str(k): float(v) for k, v in offsets.items()}
            summaries: list[str] = []
            for idx, row in clusters.iterrows():
                c_offset = chrom_offset_lookup.get(str(row["chrom"]), 0.0)
                x0 = c_offset + float(row["start"])
                x1 = c_offset + float(row["end"])
                if x1 - x0 < min_band_w:
                    mid = (x0 + x1) / 2.0
                    x0 = max(0.0, mid - min_band_w / 2.0)
                    x1 = min(total_span, mid + min_band_w / 2.0)
                ax.axvspan(x0, x1, color="#dc2626", alpha=0.16, zorder=1)
                mid_x = (x0 + x1) / 2.0
                tag_parts = [
                    f"{row['cluster_id']}: {row['chrom']} (n={row['n_mutations']}"
                ]
                if pd.notna(row["dominant_substitution"]):
                    tag_parts.append(f", {row['dominant_substitution']}")
                if bool(row["apobec_like"]):
                    tag_parts.append(", APOBEC-like")
                tag_parts.append(")")
                tag = "".join(tag_parts)
                summaries.append(
                    f"{row['cluster_id']} {row['chrom']} n={row['n_mutations']}"
                )
                ax.annotate(
                    tag,
                    xy=(
                        mid_x,
                        max(
                            thresh_y,
                            float(
                                np.log10(max(row["mean_inter_mutation_distance"], 1.0))
                            ),
                        ),
                    ),
                    xytext=(mid_x, y_top + 0.15 + (idx % 2) * 0.35),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#991b1b",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#dc2626",
                        "lw": 0.9,
                        "shrinkA": 2,
                        "shrinkB": 2,
                    },
                    zorder=4,
                )
            n_k = len(clusters)
            plural = "cluster" if n_k == 1 else "clusters"
            title_fontsize = 8.5 if compact else 10.5
            title_text = (
                f"{title_base}  |  {n_k} kataegis {plural} detected "
                f"({'; '.join(summaries[:3])}{'...' if n_k > 3 else ''})"
            )
            ax.set_title(
                _wrap_text_to_width(title_text, title_width_pts, title_fontsize),
                fontsize=title_fontsize,
            )
        else:
            dist_txt = (
                f"{int(max_mean_distance):,} bp"
                if float(max_mean_distance).is_integer()
                else f"{max_mean_distance:g} bp"
            )
            title_fontsize = 8.5 if compact else 10.0
            title_text = (
                f"{title_base}\n"
                f"No kataegis clusters detected "
                f"(min_mutations={min_mutations}, max_mean_distance<={dist_txt}; "
                f"{n_events_before_diff} variants)"
            )
            ax.set_title(
                _wrap_text_to_width(title_text, title_width_pts, title_fontsize),
                fontsize=title_fontsize,
            )
    else:
        title_fontsize = 9.5 if compact else 12.0
        ax.set_title(
            _wrap_text_to_width(title_base, title_width_pts, title_fontsize),
            fontsize=title_fontsize,
        )

    if fig_height < 3.5:
        ax.set_ylabel("log10 inter-mutation\ndistance", fontsize=8.5)
    else:
        ax.set_ylabel("log10 inter-mutation distance")
    style.style_axes(ax)
    if compact:
        style.draw_legend_cards(
            legend_ax,
            {legend_title: present},
            fontsize=8,
            title_fontsize=9.5,
            item_offset_y=0.095,
            title_offset_y=0.125,
        )
    else:
        style.draw_legend_cards(legend_ax, {legend_title: present})
    fig.tight_layout()
    if len(chrom_spans) > 1:
        _stagger_xticklabels(fig, ax)
        fig.tight_layout()  # make room for the lower label rows
    fig.kataegis_clusters = clusters
    fig.pymaftools_summary = {
        "plot_type": "rainfall",
        "sample": resolved_sample,
        "color_by": color_by,
        "n_events": n_events_before_diff,
        "n_plotted_distances": int(len(data)),
        "n_chromosomes": int(len(chrom_spans)),
        "detect_kataegis": bool(detect_kataegis),
        "n_kataegis_clusters": int(len(clusters)),
        "kataegis_clusters": [
            {
                "cluster_id": str(row["cluster_id"]),
                "chrom": str(row["chrom"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "n_mutations": int(row["n_mutations"]),
                "mean_inter_mutation_distance": float(
                    row["mean_inter_mutation_distance"]
                ),
                "dominant_substitution": (
                    str(row["dominant_substitution"])
                    if pd.notna(row["dominant_substitution"])
                    else None
                ),
                "apobec_like": bool(row["apobec_like"]),
            }
            for _, row in clusters.iterrows()
        ],
    }
    if return_clusters:
        return fig, clusters
    return fig


def infer_vaf(maf: pd.DataFrame, vaf_col: str | None = None) -> pd.Series:
    """Return the VAF of each event as a fraction.

    Uses ``vaf_col`` if given (an unknown column is an error), else
    ``t_alt_count / t_depth``, else ``t_alt_count / (t_alt_count +
    t_ref_count)``, else a VAF column such as ``VAF`` or ``t_vaf``: the same
    order as :meth:`MAF.filter_events`. A column in percent is divided by 100,
    with a warning.
    """
    return resolve_vaf(maf, vaf_col, stacklevel=_caller_stacklevel())


_MAX_OVERLAID_GENES = 3
"""``plot_vaf(by="Hugo_Symbol")`` draws gene strips above this many genes."""

_DEFAULT_TOP_GENES = 20
"""Genes ``plot_vaf(by="Hugo_Symbol")`` draws when neither genes nor top is set."""


def _variants_per_gene(data: pd.DataFrame) -> pd.DataFrame:
    """Drop rows repeating a variant within one gene (e.g. further transcripts)."""
    sample_col = _get_sample_col(data)
    # A gene-specific sample name restricts repeated_variants() to single genes.
    sample = data[sample_col]
    named = pd.DataFrame(data).assign(
        **{
            sample_col: (
                data["Hugo_Symbol"].astype(str) + "\t" + sample.astype(str)
            ).where(sample.notna())
        }
    )
    return data[~repeated_variants(named)]


def _draw_vaf_strips(ax, per_gene: dict[str, np.ndarray]) -> list:
    """Draw one jittered strip and median bar per gene; return the n= texts."""
    from . import style

    jitter = np.random.default_rng(0)
    for position, values in enumerate(per_gene.values()):
        spread = 0.0 if len(values) == 1 else 0.22
        ax.scatter(
            position + jitter.uniform(-spread, spread, len(values)),
            values,
            s=26 if len(values) <= 50 else 10,
            color=style.ACCENT,
            alpha=0.75,
            linewidths=0,
            zorder=2,
        )
        ax.hlines(
            np.median(values),
            position - 0.32,
            position + 0.32,
            color=style.TEXT_COLOR,
            linewidth=2,
            zorder=3,
        )
    ax.set_xlim(-0.6, len(per_gene) - 0.4)
    highest = max(values.max() for values in per_gene.values())
    ax.set_ylim(-0.02, max(1.02, highest * 1.02))
    ax.set_xticks(range(len(per_gene)), list(per_gene), fontstyle="italic")
    ax.set_ylabel("VAF")
    return [
        ax.annotate(
            f"n={len(values)}",
            (position, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=style.TEXT_COLOR,
        )
        for position, values in enumerate(per_gene.values())
    ]


def plot_vaf(
    maf: pd.DataFrame,
    vaf_col: str | None = None,
    by: str | None = None,
    figsize: tuple[float, float] | None = None,
    *,
    genes: list[str] | None = None,
    top: int | None = None,
    ax: Axes | None = None,
    save_path: str | os.PathLike | None = None,
    dpi: int = 300,
):
    """Draw the VAF distribution of the cohort, of groups, or per gene.

    By default one histogram of all variants. With ``genes`` or ``top``, one
    strip of points per gene with a bar at the median and the number of variants
    above. ``by`` overlays one density histogram per value of a MAF column;
    ``by="Hugo_Symbol"`` with more than three genes draws the gene strips (the
    20 genes with most variants) because the overlay would be unreadable.

    A variant annotated to several genes counts once, or once in each gene or
    group it belongs to.

    Parameters
    ----------
    maf : pd.DataFrame
        MAF table.
    vaf_col : str, optional
        VAF column; by default resolved as in :func:`infer_vaf`.
    by : str, optional
        MAF column to group by.
    figsize : tuple of float, optional
        Figure size in inches; by default ``(8, 5)``, wider for many genes.
        Ignored when ``ax`` is given.
    genes : list of str, optional
        Genes to draw, in this order.
    top : int, optional
        Draw the ``top`` genes with most variants, most first.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    save_path : str or os.PathLike, optional
        Also save the figure to this file.
    dpi : int, default 300
        Resolution of the saved file.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The new figure, or ``ax`` when it was given. What was drawn is recorded
        in its ``pymaftools_summary`` attribute.

    Raises
    ------
    ValueError
        If ``vaf_col`` or ``by`` is not a column, no variant has a VAF, or none
        of ``genes`` has one.
    """
    import matplotlib.pyplot as plt

    from . import style

    if by is not None and by not in maf.columns:
        raise ValueError(
            f"by={by!r} is not a MAF column; available columns: {list(maf.columns)}."
        )
    if genes is not None and top is not None:
        raise ValueError("Pass either genes=[...] or top=N, not both.")
    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top!r}.")
    per_gene_view = genes is not None or top is not None
    if per_gene_view and by not in (None, "Hugo_Symbol"):
        raise ValueError(f"genes/top draw one strip per gene; drop by={by!r}.")

    vaf = infer_vaf(maf, vaf_col=vaf_col)
    data = maf.assign(VAF=vaf)[vaf.notna().to_numpy()]
    if data.empty:
        raise ValueError("No numeric VAF values available.")
    if by is not None and data[by].isna().all():
        raise ValueError(f"Column {by!r} is empty for every variant with a VAF.")
    if by == "Hugo_Symbol" and data[by].nunique() > _MAX_OVERLAID_GENES:
        per_gene_view = True

    summary = {
        "plot_type": "vaf",
        "vaf_col": vaf_col,
        "n_events_without_vaf": int(vaf.isna().sum()),
    }
    notes = []
    strips = {}
    if per_gene_view:
        _require_columns(data, ["Hugo_Symbol"])
        data = _variants_per_gene(data.dropna(subset=["Hugo_Symbol"]))
        counts = data["Hugo_Symbol"].astype(str).value_counts()
        ranked = sorted(counts.index, key=lambda gene: (-counts[gene], gene))
        if genes is None:
            chosen = ranked[: top or _DEFAULT_TOP_GENES]
        else:
            requested = [genes] if isinstance(genes, str) else dict.fromkeys(genes)
            chosen = [gene for gene in requested if gene in counts.index]
            missing = [gene for gene in requested if gene not in counts.index]
            if not chosen:
                raise ValueError(
                    f"None of genes={list(requested)} has a variant with a VAF. "
                    f"Genes with most variants here: {ranked[:10]}."
                )
            if missing:
                notes.append(f"genes without a variant with a VAF: {missing}")
                warnings.warn(
                    f"{len(missing)} requested gene(s) have no variant with a VAF "
                    f"and are not drawn: {missing}.",
                    UserWarning,
                    stacklevel=_caller_stacklevel(),
                )
        values = data["VAF"].groupby(data["Hugo_Symbol"].astype(str))
        strips = {gene: values.get_group(gene).to_numpy(float) for gene in chosen}

    standalone = ax is None
    if standalone:
        if figsize is None:
            figsize = (min(max(8, 1.5 + 0.55 * len(strips)), 24), 5)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    style.style_axes(ax)

    if per_gene_view:
        count_texts = _draw_vaf_strips(ax, strips)
        if standalone:
            fig.tight_layout()
        _separate_tick_labels(ax)
        if not _fit_text_row(fig, count_texts):
            notes.append("too many genes for the width: n= labels are hidden")
        subtitle = "bar = median, n = variants"
        if genes is None:
            subtitle = (
                f"{len(strips)} of {len(ranked)} genes, most variants first; {subtitle}"
            )
        _title_above(fig, ax, "Variant Allele Frequency by Gene", subtitle, count_texts)
        summary |= {
            "layout": "gene_strips",
            "genes": list(strips),
            "n_variants": {gene: len(values) for gene, values in strips.items()},
            "median_vaf": {
                gene: float(np.median(values)) for gene, values in strips.items()
            },
        }
        if min(map(len, strips.values())) < 3:
            notes.append("some genes have fewer than 3 variants; ignore their median")
    elif by is not None:
        groups = {}
        for label, sub in data.groupby(by, observed=True):
            groups[str(label)] = sub.loc[~repeated_variants(sub), "VAF"]
            ax.hist(
                groups[str(label)], bins=30, alpha=0.5, label=str(label), density=True
            )
        ax.legend(title=by, frameon=False)
        ax.set_ylabel("Density")
        summary |= {
            "layout": "grouped_histogram",
            "by": by,
            "n_variants": {label: len(values) for label, values in groups.items()},
            "median_vaf": {
                label: float(values.median()) for label, values in groups.items()
            },
        }
    else:
        data = data[~repeated_variants(data)]
        ax.hist(data["VAF"], bins=30, color=style.ACCENT, alpha=0.9)
        ax.set_ylabel("Variants")
        summary |= {
            "layout": "histogram",
            "n_variants": len(data),
            "median_vaf": float(data["VAF"].median()),
        }
    if not per_gene_view:
        ax.set_title("Variant Allele Frequency")
        ax.set_xlabel("VAF")
    if standalone:
        fig.tight_layout()
    summary["warnings"] = notes
    return _finish_figure(fig, ax, standalone, summary, save_path, dpi)


def _interaction_observation_frame(binary) -> pd.DataFrame:
    """Return the validated observed-cell frame for an interaction analysis.

    Without an attached :class:`ObservationMask` every cell is observed. With
    one, the mask must align exactly with the table and must not mark a present
    event as unobserved (the same contract as observed-denominator frequency).
    """
    observation_mask = getattr(binary, "observation_mask", None)
    if observation_mask is None:
        return pd.DataFrame(True, index=binary.index, columns=binary.columns)
    # Validates alignment and rejects present events marked unobserved.
    observation_mask.calculate_feature_frequency(binary)
    return observation_mask.to_frame().astype(bool)


def _patient_ids(table) -> tuple[pd.Series | None, str | None]:
    """Return ``(patient ID per sample, ID source)``, or ``(None, None)``.

    The attached :class:`~pymaftools.core.SampleManifest` is the declared source;
    ``sample_metadata["patient_id"]`` is used without one. Blank IDs are missing.
    """
    if table.sample_manifest is not None:
        declared = table.sample_manifest.to_frame()["patient_id"]
        source = "sample_manifest"
    elif "patient_id" in table.sample_metadata.columns:
        declared = table.sample_metadata["patient_id"]
        source = "sample_metadata.patient_id"
    else:
        return None, None
    declared = declared.reindex(table.columns)
    # Plain text also stops categorical IDs from adding patients without samples.
    text = declared.astype(str)
    return text.where(declared.notna() & text.str.strip().ne("")), source


def _patient_ids_from_barcodes(samples: pd.Index) -> pd.Series | None:
    """Guess patients when every sample is a TCGA barcode (for a warning only)."""
    names = samples.to_series().astype(str)
    if not names.str.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(-.+)?").all():
        return None
    return names.str[:12]


def _required_patient_ids(table) -> tuple[pd.Series, str]:
    """Return :func:`_patient_ids`, raising when a sample has no patient."""
    patient_ids, source = _patient_ids(table)
    if patient_ids is None:
        raise ValueError(
            'analysis_unit="patient" needs patient IDs, but the table has neither a '
            "SampleManifest nor a 'patient_id' column in sample_metadata. Set "
            'table.sample_metadata["patient_id"] = [...] (one ID per sample, in the '
            "order of table.columns; for TCGA barcodes table.columns.str[:12]), or "
            "attach table.with_scientific_context(sample_manifest=SampleManifest(...))."
        )
    missing = patient_ids.index[patient_ids.isna()].tolist()
    if missing:
        raise ValueError(
            f'analysis_unit="patient" needs a patient ID for every sample, but {source} '
            f"is missing for {len(missing)} sample(s) (e.g. {missing[:5]}). Fill the "
            "IDs in or drop these samples with table.subset(samples=[...])."
        )
    return patient_ids, source


def _interaction_events(table, analysis_unit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return boolean ``(present, observed)`` frames, features x analysis units.

    With ``analysis_unit="patient"`` a feature is present (or observed) in a
    patient when it is present (or observed) in any of the patient's samples.
    """
    binary = table.to_binary_table().astype(bool)
    observed = _interaction_observation_frame(binary)
    present = pd.DataFrame(binary).astype(bool) & observed
    if analysis_unit == "patient":
        patient_ids, _ = _required_patient_ids(table)
        present = present.T.groupby(patient_ids, sort=False).any().T
        observed = observed.T.groupby(patient_ids, sort=False).any().T
    return present, observed


def _most_mutated_genes(present: pd.DataFrame, top: int) -> pd.Index:
    return present.sum(axis=1).sort_values(ascending=False).head(top).index


_INTERACTION_COLUMNS = [
    "gene1",
    "gene2",
    "odds_ratio",
    "p_value",
    "both_mutated",
    "gene2_only",
    "gene1_only",
    "neither_mutated",
    "jointly_observed",
    "tested",
    "adjusted_p_value",
    "tested_family_size",
    "interaction",
    "is_significant",
    "test_method",
    "n_strata",
]


def _interaction_strata(
    table, present, observed, burden_strata, strata_col, *, patient_ids=None
):
    """Return ``(stratum label per sample, burden source, burden stratum count)``.

    All three are ``None`` when unstratified. ``burden_strata`` splits samples at
    the quantiles of mutation burden. Samples with equal burden always share a
    stratum, so labels do not depend on sample order and tied quantiles give
    fewer strata than requested (one if every burden is equal). The burden is
    ``sample_metadata["mutations_count"]`` when present (set by
    ``MAF.to_gene_table()`` from all events, so it survives feature subsetting);
    otherwise it is the number of mutated (observed) features per sample in the
    table. ``strata_col`` adds a ``sample_metadata`` column (e.g. cancer subtype)
    as a further stratifier.

    With ``patient_ids`` the frames hold patients and so do the labels. A
    patient's burden is then the maximum ``mutations_count`` of its samples (a
    sum would count shared variants repeatedly), or the number of mutated
    features after merging. ``strata_col`` must agree within each patient.
    """
    if burden_strata is None and strata_col is None:
        return None, None, None
    burden_source = None
    burden_strata_actual = None
    labels = pd.Series("all", index=present.columns, dtype=object)
    if burden_strata is not None:
        if (
            isinstance(burden_strata, bool)
            or not isinstance(burden_strata, (int, np.integer))
            or burden_strata < 2
        ):
            raise ValueError(
                f"burden_strata must be an integer >= 2 or None, got {burden_strata!r}. "
                "Pass e.g. burden_strata=4 to stratify by mutation-burden quartiles."
            )
        metadata = table.sample_metadata
        if (
            "mutations_count" in metadata.columns
            and metadata["mutations_count"].notna().all()
        ):
            burden = metadata["mutations_count"].astype(float)
            if patient_ids is not None:
                burden = burden.groupby(patient_ids).max()
            burden = burden.reindex(present.columns)
            burden_source = "sample_metadata.mutations_count"
        else:
            burden = (present & observed).sum(axis=0)
            burden_source = "mutated_features_in_table"
        bins = pd.qcut(burden, int(burden_strata), labels=False, duplicates="drop")
        # With one distinct burden qcut has no interval and returns only NaN.
        bins = bins.fillna(0)
        burden_strata_actual = int(bins.nunique())
        labels = labels + "|burden_q" + bins.astype(int).astype(str)
    if strata_col is not None:
        metadata = table.sample_metadata
        if strata_col not in metadata.columns:
            raise ValueError(
                f"strata_col {strata_col!r} is not a sample_metadata column. "
                f"Available columns: {sorted(map(str, metadata.columns))}."
            )
        samples = present.columns if patient_ids is None else patient_ids.index
        values = metadata[strata_col].reindex(samples)
        if values.isna().any():
            missing = values.index[values.isna()].tolist()[:5]
            raise ValueError(
                f"strata_col {strata_col!r} is missing for {int(values.isna().sum())} "
                f"sample(s) (e.g. {missing}); fill or drop them before stratifying."
            )
        values = values.astype(str)
        if patient_ids is not None:
            values = _patient_stratum(values, patient_ids, strata_col)
        labels = labels + "|" + values
    return labels, burden_source, burden_strata_actual


def _patient_stratum(values: pd.Series, patient_ids: pd.Series, strata_col: str):
    """Reduce a per-sample stratum to one per patient; raise if samples disagree."""
    by_patient = values.groupby(patient_ids, sort=False)
    conflicting = by_patient.unique()[by_patient.nunique() > 1]
    if not conflicting.empty:
        examples = {
            patient: sorted(found) for patient, found in conflicting.iloc[:5].items()
        }
        raise ValueError(
            f"strata_col {strata_col!r} differs between the samples of "
            f"{len(conflicting)} patient(s) (e.g. {examples}), but "
            'analysis_unit="patient" needs one value per patient. Correct '
            f"table.sample_metadata[{strata_col!r}], or keep only the samples to "
            "analyse with table.subset(samples=[...])."
        )
    return by_patient.first()


def _stratified_pair_test(gene1_present, gene2_present, jointly_observed, strata):
    """Mantel-Haenszel pooled odds ratio and CMH p-value over informative strata.

    A stratum is informative when its 2 x 2 table has every row and column
    margin non-zero; other strata carry no information about association.
    Swapping the two genes transposes every table, which leaves both the pooled
    odds ratio and the CMH statistic unchanged.
    """
    from statsmodels.stats.contingency_tables import StratifiedTable

    tables = []
    for label in pd.unique(strata):
        in_stratum = jointly_observed & strata.eq(label).to_numpy()
        g1 = gene1_present & in_stratum
        g2 = gene2_present & in_stratum
        g1_absent = ~gene1_present & in_stratum
        g2_absent = ~gene2_present & in_stratum
        counts = np.array(
            [
                [int((g1 & g2).sum()), int((g1_absent & g2).sum())],
                [int((g1 & g2_absent).sum()), int((g1_absent & g2_absent).sum())],
            ],
            dtype=float,
        )
        if (counts.sum(axis=0) > 0).all() and (counts.sum(axis=1) > 0).all():
            tables.append(counts)
    if not tables:
        return np.nan, np.nan, 0
    stratified = StratifiedTable(tables)
    p_value = float(stratified.test_null_odds(correction=False).pvalue)
    return float(stratified.oddsratio_pooled), p_value, len(tables)


def somatic_interactions(
    table,
    top: int = 25,
    alpha: float = 0.05,
    *,
    burden_strata: int | None = None,
    strata_col: str | None = None,
    analysis_unit: Literal["sample", "patient"] = "sample",
    _warning_stacklevel: int = 2,
) -> pd.DataFrame:
    """Pairwise Fisher tests for co-occurrence / mutual exclusivity.

    The interaction hypothesis is undirected, so each selected gene pair is
    tested once. The Benjamini-Hochberg correction is applied to the unique
    unordered-pair family of *testable* pairs; self-pairs and mirrored matrix
    entries are not included. This is intentional and differs from the
    matrix-cell correction used by ``maftools::somaticInteractions``.

    When the table carries an :class:`~pymaftools.core.ObservationMask`, each
    pair's 2 x 2 table is built only from samples observed for *both* genes
    (reported as ``jointly_observed``); an unobserved cell is never counted as
    mutation absence. A pair with no jointly observed sample is reported with
    ``tested=False`` and missing statistics, and is excluded from the BH family.
    ``tested_family_size`` records the number of pairs in that family.

    By default each pair uses Fisher's exact test. Passing ``burden_strata``
    (number of mutation-burden quantile bins; samples with equal burden share a
    bin, and a warning is issued when ties leave fewer bins) and/or ``strata_col`` (a
    ``sample_metadata`` column such as subtype) switches to a stratified
    Mantel-Haenszel test: the pooled odds ratio and the Cochran-Mantel-Haenszel
    p-value are computed over strata whose 2 x 2 table is informative. This
    removes co-occurrence that arises only because hypermutated samples carry
    more mutations in every gene, or exclusivity that arises only because two
    genes are specific to different subtypes. Count columns stay pooled over
    all jointly observed samples; ``test_method`` and ``n_strata`` record the
    test used, and the provenance record holds the requested and actual number of
    burden bins (``burden_strata``, ``burden_strata_actual``).

    Every sample counts as independent by default. When several samples belong to
    one patient, their shared mutations are counted repeatedly; this warns and
    leaves the numbers unchanged. ``analysis_unit="patient"`` merges the samples
    of each patient before testing: a gene is mutated (or observed) in a patient
    if it is mutated (or observed) in any of the patient's samples, genes are
    ranked for ``top`` by patient counts, and all count columns are patients. The
    patient's burden is the highest ``sample_metadata["mutations_count"]`` among
    its samples (a sum would count shared variants repeatedly), or without that
    column the number of mutated features after merging; ``strata_col`` must have
    one value per patient. Patient IDs come from the attached
    :class:`~pymaftools.core.SampleManifest`, otherwise from
    ``sample_metadata["patient_id"]``. TCGA barcodes are recognised for the
    warning only. The provenance records ``analysis_unit``, ``patient_id_source``,
    ``sample_count`` and ``patient_count`` when patients are the unit or have
    several samples.
    """
    if isinstance(top, bool) or not isinstance(top, (int, np.integer)) or top < 1:
        raise ValueError(
            f"top must be a positive integer >= 1, got {top!r}. "
            "Pass e.g. top=25 to test pairs among the top 25 mutated genes."
        )
    top = int(top)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.number))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(
            f"alpha must be a significance threshold strictly between 0 and 1, "
            f"got {alpha!r}. Pass e.g. alpha=0.05."
        )
    alpha = float(alpha)
    if analysis_unit not in ("sample", "patient"):
        raise ValueError(
            "analysis_unit must be either 'sample' or 'patient', got "
            f"{analysis_unit!r}."
        )

    present, observed = _interaction_events(table, analysis_unit)
    unit_count = present.shape[1]
    genes = _most_mutated_genes(present, top)
    if analysis_unit == "patient":
        patient_ids, patient_id_source = _required_patient_ids(table)
    else:
        patient_ids, patient_id_source = _patient_ids(table)
        if patient_ids is None:
            patient_ids = _patient_ids_from_barcodes(table.columns)
            patient_id_source = "tcga_barcode"
    repeated_patients = _repeated_patients(patient_ids)
    if analysis_unit == "sample" and not repeated_patients.empty:
        _warn_repeated_patients(
            repeated_patients,
            from_barcodes=patient_id_source == "tcga_barcode",
            top=top,
            stacklevel=_warning_stacklevel + 1,
        )
    strata, burden_source, burden_strata_actual = _interaction_strata(
        table,
        present,
        observed,
        burden_strata,
        strata_col,
        patient_ids=patient_ids if analysis_unit == "patient" else None,
    )
    if burden_strata is not None and burden_strata_actual < burden_strata:
        _warn_fewer_burden_strata(
            burden_strata,
            burden_strata_actual,
            unit=analysis_unit,
            stacklevel=_warning_stacklevel + 1,
        )
    present = present.loc[genes]
    observed = observed.loc[genes]
    test_method = "fisher" if strata is None else "mantel_haenszel"
    rows = []
    # ``combinations`` enumerates each biological (unordered) pair exactly once.
    for gene1, gene2 in combinations(genes, 2):
        jointly_observed = observed.loc[gene1] & observed.loc[gene2]
        gene1_mutated = present.loc[gene1] & jointly_observed
        gene2_mutated = present.loc[gene2] & jointly_observed
        gene1_absent = ~present.loc[gene1] & jointly_observed
        gene2_absent = ~present.loc[gene2] & jointly_observed
        both_mutated = int((gene1_mutated & gene2_mutated).sum())
        gene2_only = int((gene1_absent & gene2_mutated).sum())
        gene1_only = int((gene1_mutated & gene2_absent).sum())
        neither_mutated = int((gene1_absent & gene2_absent).sum())
        jointly_observed_count = int(jointly_observed.sum())
        tested = jointly_observed_count > 0
        n_strata = 1
        if tested and strata is not None:
            odds_ratio, p_value, n_strata = _stratified_pair_test(
                present.loc[gene1].to_numpy(),
                present.loc[gene2].to_numpy(),
                jointly_observed.to_numpy(),
                strata,
            )
            tested = n_strata > 0
        elif tested:
            odds_ratio, p_value = fisher_exact(
                [
                    [both_mutated, gene2_only],
                    [gene1_only, neither_mutated],
                ]
            )
        if not tested:
            # No sample (or no informative stratum) informs this pair.
            odds_ratio, p_value, n_strata = np.nan, np.nan, 0
        rows.append(
            {
                "gene1": gene1,
                "gene2": gene2,
                "odds_ratio": odds_ratio,
                "p_value": p_value,
                "both_mutated": both_mutated,
                "gene2_only": gene2_only,
                "gene1_only": gene1_only,
                "neither_mutated": neither_mutated,
                "jointly_observed": jointly_observed_count,
                "tested": tested,
                "test_method": test_method,
                "n_strata": n_strata,
            }
        )
    result = pd.DataFrame(rows)
    parameters = {"top": top, "alpha": alpha}
    if analysis_unit == "patient" or not repeated_patients.empty:
        parameters.update(
            {
                "analysis_unit": analysis_unit,
                "patient_id_source": patient_id_source,
                "sample_count": len(patient_ids),
                "patient_count": int(patient_ids.nunique()),
            }
        )
    if strata is not None:
        parameters.update(
            {
                "burden_strata": burden_strata,
                "burden_strata_actual": burden_strata_actual,
                "strata_col": strata_col,
                "burden_source": burden_source,
                "test_method": test_method,
            }
        )
    provenance = provenance_for_table("somatic_interactions", table, parameters)
    if result.empty:
        return attach_provenance(pd.DataFrame(columns=_INTERACTION_COLUMNS), provenance)
    tested_pairs = result["tested"].to_numpy(dtype=bool)
    result["adjusted_p_value"] = np.nan
    if tested_pairs.any():
        # Correct only the distinct, testable interaction hypotheses.
        result.loc[tested_pairs, "adjusted_p_value"] = multipletests(
            result.loc[tested_pairs, "p_value"], method="fdr_bh"
        )[1]
    result["tested_family_size"] = int(tested_pairs.sum())
    result["interaction"] = np.select(
        [~tested_pairs, result["odds_ratio"] >= 1],
        ["Not tested", "Co-occurrence"],
        default="Mutual exclusivity",
    )
    result["is_significant"] = tested_pairs & (result["adjusted_p_value"] < alpha)
    _warn_interaction_pitfalls(
        result,
        unit_count=unit_count,
        unit=analysis_unit,
        burden_adjusted=burden_strata is not None and burden_strata_actual > 1,
        stacklevel=_warning_stacklevel + 1,
    )
    result = result.sort_values("adjusted_p_value", na_position="last")
    return attach_provenance(result, provenance)


def _repeated_patients(patient_ids: pd.Series | None) -> pd.Series:
    """Return the sample count of every patient with more than one sample."""
    if patient_ids is None:
        return pd.Series(dtype=int)
    samples_per_patient = patient_ids.value_counts()
    return samples_per_patient[samples_per_patient > 1]


def _warn_repeated_patients(
    repeated_patients: pd.Series, *, from_barcodes: bool, top: int, stacklevel: int
) -> None:
    """Warn that samples of one patient are tested as if they were independent."""
    import warnings

    count = len(repeated_patients)
    subject = "1 patient has" if count == 1 else f"{count} patients have"
    examples = ", ".join(
        f"{patient}: {samples}" for patient, samples in repeated_patients[:3].items()
    )
    fix = f'table.somatic_interactions(top={top}, analysis_unit="patient")'
    if from_barcodes:
        examples += "; patients read from the TCGA barcodes"
        fix = 'table.sample_metadata["patient_id"] = table.columns.str[:12]; ' + fix
    warnings.warn(
        f"{subject} several samples in this table ({examples}), but every sample is "
        "tested as independent: mutations shared by a patient's samples are counted "
        "repeatedly, which usually makes p-values too small. To merge each patient's "
        f'samples first, add analysis_unit="patient", e.g. {fix}.',
        UserWarning,
        stacklevel=stacklevel,
    )


def _warn_fewer_burden_strata(
    requested: int, actual: int, *, unit: str, stacklevel: int
) -> None:
    """Warn that tied burdens left fewer strata than ``burden_strata``."""
    import warnings

    if actual > 1:
        consequence = "the burden adjustment is coarser than requested"
    else:
        consequence = "the test is not adjusted for mutation burden"
    warnings.warn(
        f"burden_strata={requested} produced only {actual} burden bin(s) "
        f"because many {unit}s share the same mutation burden ({unit}s with equal "
        f"burden are never split); {consequence}. If "
        "this table holds only a few genes, set "
        'sample_metadata["mutations_count"] to the burden over all genes.',
        UserWarning,
        stacklevel=stacklevel,
    )


def _warn_interaction_pitfalls(
    result: pd.DataFrame,
    *,
    unit_count: int,
    unit: str,
    burden_adjusted: bool = False,
    stacklevel: int = 3,
) -> None:
    """Warn (never alter results) when the interaction table is likely misleading.

    The numbers stay exactly as computed; these warnings exist because a
    plausible-looking heatmap is easy to over-interpret, by people and by
    automated agents alike.
    """
    import warnings

    if unit_count < 10:
        warnings.warn(
            f"somatic_interactions on only {unit_count} {unit}s: Fisher tests "
            "have almost no power here; treat the table as descriptive.",
            UserWarning,
            stacklevel=stacklevel,
        )
    # Untested pairs (no jointly observed sample) are outside the tested family.
    tested = result[result["tested"]] if "tested" in result else result
    n_pairs = len(tested)
    if n_pairs >= 10 and not burden_adjusted:
        cooccur = tested["is_significant"] & tested["interaction"].eq("Co-occurrence")
        share = float(cooccur.mean())
        if share > 0.5:
            unit_argument = ', analysis_unit="patient"' if unit == "patient" else ""
            warnings.warn(
                f"{share:.0%} of {n_pairs} gene pairs are significant "
                "co-occurrences. Such pervasive co-occurrence usually reflects "
                "differences in mutation burden (hypermutated samples, long genes "
                "such as TTN/MUC16) rather than gene-gene interaction; consider "
                "stratifying by TMB or excluding hypermutators before "
                "interpreting individual pairs, e.g. "
                "table.somatic_interactions(top=..., burden_strata=4"
                f"{unit_argument}).",
                UserWarning,
                stacklevel=stacklevel,
            )


def _unbroken(phrase: str) -> str:
    """Use non-breaking spaces, so wrapping keeps a number next to its noun."""
    return phrase.replace(" ", "\u00a0")


def _interaction_caption(stats, unit_count: int, alpha: float) -> str:
    """Describe the test, strata, unit and marks of the interaction heatmap."""
    parameters = get_provenance(stats)["parameters"]
    strata = []
    if parameters.get("burden_strata") is not None:
        bin_count = parameters["burden_strata_actual"]
        bins = "1 bin" if bin_count == 1 else f"{bin_count} bins"
        strata.append(f"mutation burden ({_unbroken(bins)})")
    if parameters.get("strata_col") is not None:
        strata.append(str(parameters["strata_col"]))
    if strata:
        test = "Mantel-Haenszel test stratified by " + " and ".join(strata)
    else:
        test = "Fisher's exact test"

    unit = parameters.get("analysis_unit", "sample")
    # A pair uses only units observed for both genes, so n is then a maximum.
    partly_observed = stats["jointly_observed"].lt(unit_count).any()
    units = f"n {'up to' if partly_observed else '='} {unit_count} {unit}s"
    if unit == "patient" and parameters["sample_count"] > unit_count:
        units += f" ({parameters['sample_count']} samples)"
    return f"{test}; {_unbroken(units)}\n* FDR < {alpha:.2g}; grey = not tested"


def _add_interaction_title(ax, caption: str) -> None:
    """Title the heatmap with ``caption`` below in small type, wrapped to fit."""
    import textwrap

    from . import style

    font_size = 8
    # The heatmap is not centred in the figure: use 85% of the width, at an
    # average glyph width of 0.56 em.
    usable_points = 0.85 * ax.figure.get_figwidth() * 72
    characters = max(int(usable_points / (0.56 * font_size)), 1)
    lines = [
        line
        for paragraph in caption.split("\n")
        for line in textwrap.wrap(paragraph, characters)
    ]
    ax.annotate(
        "\n".join(lines),
        xy=(0.5, 1),
        xycoords="axes fraction",
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=font_size,
        color=style.TEXT_COLOR,
        parse_math=False,
    )
    ax.set_title("Somatic interactions", pad=10 + 1.3 * font_size * len(lines))


def _separate_tick_labels(ax) -> None:
    """Turn gene labels upright (x) or level (y) if neighbours nearly touch.

    seaborn checks this too, but before the title and the layout shrink the cells.
    """
    ax.figure.draw_without_rendering()
    minimum_gap = 3 * ax.figure.dpi / 72
    x_boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
    y_boxes = [label.get_window_extent() for label in ax.get_yticklabels()]
    if any(b.x0 - a.x1 < minimum_gap for a, b in zip(x_boxes, x_boxes[1:])):
        ax.tick_params(axis="x", rotation=90)
    if any(a.y0 - b.y1 < minimum_gap for a, b in zip(y_boxes, y_boxes[1:])):
        ax.tick_params(axis="y", rotation=0)


def plot_somatic_interactions(
    table,
    top: int = 25,
    alpha: float = 0.05,
    figsize=(8, 7),
    *,
    burden_strata: int | None = None,
    strata_col: str | None = None,
    analysis_unit: Literal["sample", "patient"] = "sample",
    _warning_stacklevel: int = 2,
):
    """Draw a signed -log10(FDR) interaction heatmap.

    Each upper-triangle cell is ``sign(log OR) * -log10(BH-FDR)``: red for
    co-occurrence, blue for mutual exclusivity, and colour strength proportional
    to the *evidence*, not the effect size. A pair that was never co-mutated in
    a few samples (odds ratio 0) but is far from significant therefore stays
    pale instead of looking like the strongest exclusivity in the figure.
    ``*`` marks FDR < ``alpha``; grey cells were not tested (no jointly
    observed sample). Odds ratios themselves are in the returned statistics.
    ``burden_strata``, ``strata_col`` and ``analysis_unit`` select the test as in
    :func:`somatic_interactions`. The caption under the title names the test, its
    strata and the number of samples or patients.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, pandas.DataFrame)
        The figure and the statistics from :func:`somatic_interactions`. The
        figure's :func:`~pymaftools.plot.summary.figure_summary` includes
        ``n_tested``, ``n_significant``, ``n_infinite_or_zero_odds_ratio``,
        ``test_method`` and ``analysis_unit``.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    from . import style

    stats = somatic_interactions(
        table,
        top=top,
        alpha=alpha,
        burden_strata=burden_strata,
        strata_col=strata_col,
        analysis_unit=analysis_unit,
        _warning_stacklevel=_warning_stacklevel + 1,
    )
    present, _ = _interaction_events(table, analysis_unit)
    genes = _most_mutated_genes(present, top).tolist()
    mat = pd.DataFrame(np.nan, index=genes, columns=genes)
    untested = pd.DataFrame(False, index=genes, columns=genes)
    for _, row in stats.iterrows():
        if not row["tested"]:
            # no jointly observed samples: drawn grey, never as evidence
            untested.loc[row["gene1"], row["gene2"]] = True
            untested.loc[row["gene2"], row["gene1"]] = True
            continue
        direction = 1.0 if row["odds_ratio"] >= 1 else -1.0
        # BH-adjusted p-values are never 0 in practice; floor avoids inf.
        evidence = -np.log10(max(float(row["adjusted_p_value"]), 1e-300))
        value = direction * evidence
        mat.loc[row["gene1"], row["gene2"]] = value
        mat.loc[row["gene2"], row["gene1"]] = value
    annotations = pd.DataFrame("", index=genes, columns=genes)
    for _, row in stats.loc[stats["is_significant"]].iterrows():
        annotations.loc[row["gene1"], row["gene2"]] = "*"
        annotations.loc[row["gene2"], row["gene1"]] = "*"
    threshold = -np.log10(alpha)
    observed_max = (
        float(np.nanmax(np.abs(mat.values))) if mat.notna().any().any() else 0.0
    )
    # Keep the significance threshold well inside the scale so "significant"
    # always reads as a clearly saturated colour.
    vmax = max(observed_max, 2 * threshold)
    triangle_mask = np.tril(np.ones(mat.shape, dtype=bool))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("white")
    sns.heatmap(
        mat,
        cmap=style.DIVERGING_CMAP,
        center=0,
        vmin=-vmax,
        vmax=vmax,
        ax=ax,
        square=True,
        mask=mat.isna() | triangle_mask,
        annot=annotations,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar=False,
    )
    if (untested.to_numpy() & ~triangle_mask).any():
        sns.heatmap(
            untested.where(untested & ~triangle_mask).astype(float),
            cmap=["#d9d9d9"],
            ax=ax,
            square=True,
            mask=~(untested.to_numpy() & ~triangle_mask),
            linewidths=0.5,
            linecolor="white",
            cbar=False,
        )
    unit_count = present.shape[1]
    _add_interaction_title(ax, _interaction_caption(stats, unit_count, alpha))
    ax.tick_params(length=0)
    style.add_vertical_colorbar(
        ax,
        style.DIVERGING_CMAP,
        -vmax,
        vmax,
        label="signed -log10(FDR)\n(+ co-occurrence / - exclusivity)",
    )
    fig.tight_layout()
    _separate_tick_labels(ax)
    fig.tight_layout()
    fig.pymaftools_summary = _interaction_figure_summary(stats, alpha, unit_count)
    return fig, stats


def _interaction_figure_summary(
    stats: pd.DataFrame, alpha: float, unit_count: int
) -> dict:
    """Domain facts for ``figure_summary`` of the interaction heatmap."""
    parameters = get_provenance(stats)["parameters"]
    test = {
        "test_method": parameters.get("test_method", "fisher"),
        "burden_strata_actual": parameters.get("burden_strata_actual"),
        "strata_col": parameters.get("strata_col"),
        "analysis_unit": parameters.get("analysis_unit", "sample"),
        "n_units": unit_count,
    }
    if stats.empty:
        return {
            "plot_type": "somatic_interactions",
            **test,
            "n_pairs": 0,
            "warnings": ["no gene pairs to test: the heatmap is empty"],
        }
    tested = stats[stats["tested"]]
    odds = tested["odds_ratio"].astype(float)
    extreme = int((np.isinf(odds) | odds.eq(0)).sum())
    significant = tested[tested["is_significant"]]
    record = {
        "plot_type": "somatic_interactions",
        **test,
        "color_scale": "sign(log odds ratio) * -log10(BH FDR)",
        "alpha": alpha,
        "n_pairs": int(len(stats)),
        "n_tested": int(len(tested)),
        "n_significant": int(len(significant)),
        "n_significant_cooccurrence": int(
            significant["interaction"].eq("Co-occurrence").sum()
        ),
        "n_significant_exclusivity": int(
            significant["interaction"].eq("Mutual exclusivity").sum()
        ),
        "n_infinite_or_zero_odds_ratio": extreme,
        "significant_pairs": [
            {
                "gene1": str(row.gene1),
                "gene2": str(row.gene2),
                "interaction": row.interaction,
                "adjusted_p_value": float(row.adjusted_p_value),
            }
            for row in significant.itertuples()
        ],
    }
    warnings_list = []
    if test["analysis_unit"] == "sample" and "patient_count" in parameters:
        warnings_list.append(
            "several samples of one patient are tested as independent; "
            'analysis_unit="patient" merges them'
        )
    if record["n_significant"] == 0:
        warnings_list.append(
            f"no gene pair reaches FDR < {alpha:g}; colours show weak evidence only"
        )
    if extreme:
        warnings_list.append(
            f"{extreme} of {len(tested)} tested pairs have an odds ratio of 0 or "
            "infinity (a zero cell, usually sparse counts); do not read them as "
            "strong effects"
        )
    if len(tested) >= 10 and record["n_significant_cooccurrence"] > 0.5 * len(tested):
        warnings_list.append(
            f"{record['n_significant_cooccurrence']} of {len(tested)} pairs are "
            "significant co-occurrences: likely mutation-burden confounding "
            "(hypermutators, long genes), not gene-gene interaction"
        )
    record["warnings"] = warnings_list
    return record


def _caller_stacklevel() -> int:
    """``stacklevel`` that points a warning at the code calling pymaftools.

    The functions here are reached directly or through one or two accessor
    layers, so no fixed number is right for every entry point.
    """
    package = __name__.partition(".")[0]
    level = 1
    frame = sys._getframe(1)
    while (
        frame.f_back is not None
        and frame.f_globals.get("__name__", "").partition(".")[0] == package
    ):
        frame = frame.f_back
        level += 1
    return level


def _resolve_sample_universe(samples, event_samples: pd.Series, argument: str):
    """Return ``(sample IDs, source)`` for one cohort.

    ``samples`` is a ``SampleManifest`` (its eligible samples are used), an
    iterable of sample IDs, or ``None`` for the samples seen in the events.
    Events from samples outside a declared universe are an error.
    """
    from ..core.SampleManifest import SampleManifest

    observed = pd.Index(event_samples.dropna().unique())
    if samples is None:
        return observed, "maf_events"
    if isinstance(samples, SampleManifest):
        samples.validate_event_samples(observed)
        return samples.eligible_samples, "sample_manifest"
    if isinstance(samples, (str, bytes, pd.DataFrame)):
        raise TypeError(
            f"{argument} must be a list of sample IDs or a SampleManifest, got "
            f"{type(samples).__name__}."
        )
    declared = pd.Index(list(samples)).unique()
    if declared.empty or declared.hasnans:
        raise ValueError(
            f"{argument} must hold at least one sample ID and no missing values."
        )
    unknown = observed.difference(declared)
    if not unknown.empty:
        raise ValueError(
            f"{len(unknown)} sample(s) with mutation events are missing from "
            f"{argument}: {unknown[:5].tolist()}"
            f"{' ...' if len(unknown) > 5 else ''}. Check that the IDs use the "
            "same barcode level (aliquot / sample / patient), or restrict the "
            "events first with maf.select_samples(samples)."
        )
    return declared, "sample_list"


def _warn_comparison_pitfalls(cohorts, undeclared: list[str]) -> None:
    """Warn about event-only denominators and kept non-nonsynonymous events.

    ``cohorts`` holds ``(name, maf)`` pairs; ``undeclared`` names the
    ``compare_cohorts`` arguments that were left out.
    """
    from ..core.MAF import MAF

    if undeclared:
        warnings.warn(
            f"compare_cohorts() was called without {' and '.join(undeclared)}, so "
            "the denominator is the number of samples that have at least one row "
            "in the MAF. Samples without mutations have no rows; leaving them out "
            "inflates frequencies and can change which genes are significant. "
            "Pass every profiled sample, e.g. compare_cohorts(other, "
            "cohort1_samples=all_ids_1, cohort2_samples=all_ids_2) (ID lists or "
            "SampleManifest objects), or use the denominator-aware "
            "PivotTable.mutation_enrichment_test().",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
    kept_classes = {}
    for name, maf in cohorts:
        if "Variant_Classification" not in maf.columns:
            continue
        classes = set(maf["Variant_Classification"].dropna().astype(str))
        kept = sorted(
            label for label in classes - set(MAF.nonsynonymous_types) if label.strip()
        )
        if kept:
            kept_classes[name] = kept
    if kept_classes:
        described = "; ".join(
            f"{name}: {kept[:6]}{'...' if len(kept) > 6 else ''}"
            for name, kept in kept_classes.items()
        )
        warnings.warn(
            "compare_cohorts is keeping non-nonsynonymous events (such as Silent) "
            f"in {described}. They count as mutations. For a driver-focused "
            "comparison, call maf.filter_maf(MAF.nonsynonymous_types) on both "
            "cohorts first; ignore this warning if keeping them is intended.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )


def _odds_ratio_interval(
    cohort1_mutated,
    cohort1_wildtype,
    cohort2_mutated,
    cohort2_wildtype,
    confidence_level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Woolf log-odds-ratio confidence limits for one 2 x 2 table per gene.

    Tables with a zero cell get the Haldane-Anscombe correction (0.5 added to
    each cell). The side on which the sample odds ratio is unbounded stays
    open: ``ci_low`` is 0 when the ratio is 0, ``ci_high`` is ``inf`` when it
    is ``inf``, and both hold when it is undefined.
    """
    cells = np.column_stack(
        [cohort1_mutated, cohort1_wildtype, cohort2_mutated, cohort2_wildtype]
    ).astype(float)
    zero_numerator = (cells[:, 0] == 0) | (cells[:, 3] == 0)
    zero_denominator = (cells[:, 1] == 0) | (cells[:, 2] == 0)
    cells[zero_numerator | zero_denominator] += 0.5
    log_odds_ratio = np.log(cells) @ np.array([1.0, -1.0, -1.0, 1.0])
    margin = norm.ppf(0.5 + confidence_level / 2) * np.sqrt((1 / cells).sum(axis=1))
    ci_low = np.where(zero_numerator, 0.0, np.exp(log_odds_ratio - margin))
    ci_high = np.where(zero_denominator, np.inf, np.exp(log_odds_ratio + margin))
    return ci_low, ci_high


def compare_cohorts(
    cohort1_maf: pd.DataFrame,
    cohort2_maf: pd.DataFrame,
    cohort1_name: str | None = None,
    cohort2_name: str | None = None,
    min_mutated: int = 1,
    *,
    cohort1_samples: Iterable[object] | SampleManifest | None = None,
    cohort2_samples: Iterable[object] | SampleManifest | None = None,
    name1: str | None = None,
    name2: str | None = None,
) -> pd.DataFrame:
    """Compare gene mutation frequencies between two MAF cohorts.

    ``cohort1_samples`` and ``cohort2_samples`` list every profiled sample of
    each cohort (IDs or a ``SampleManifest``), including samples without any
    mutation. Without them the denominators count only samples that have rows
    in the MAF, and a ``UserWarning`` says so.

    ``odds_ratio`` is the odds of a sample being mutated in ``cohort1_maf``
    divided by the odds in ``cohort2_maf``: above 1 the gene is mutated more
    often in the first cohort, below 1 in the second. ``0`` and ``inf`` are
    reported as such (no continuity correction). ``ci_low`` and ``ci_high``
    are its 95% Woolf limits, with the Haldane-Anscombe correction for tables
    with a zero cell; an infinite ratio has ``ci_high = inf`` and a zero ratio
    has ``ci_low = 0``. The denominators used are in
    ``{cohort}_denominator``.
    """
    if cohort1_name is not None and name1 is not None:
        raise ValueError(
            f"Cannot pass both cohort1_name={cohort1_name!r} and legacy alias "
            f"name1={name1!r}; pass only cohort1_name."
        )
    if cohort2_name is not None and name2 is not None:
        raise ValueError(
            f"Cannot pass both cohort2_name={cohort2_name!r} and legacy alias "
            f"name2={name2!r}; pass only cohort2_name."
        )
    cohort1_name = (
        cohort1_name
        if cohort1_name is not None
        else (name1 if name1 is not None else "Cohort1")
    )
    cohort2_name = (
        cohort2_name
        if cohort2_name is not None
        else (name2 if name2 is not None else "Cohort2")
    )
    if (
        isinstance(min_mutated, bool)
        or not isinstance(min_mutated, (int, np.integer))
        or min_mutated < 1
    ):
        raise ValueError(
            f"min_mutated must be a positive integer >= 1, got {min_mutated!r}. "
            "Pass min_mutated=1 to include every gene mutated in at least one cohort."
        )
    min_mutated = int(min_mutated)

    cohort1_sample_col = _get_sample_col(cohort1_maf)
    cohort2_sample_col = _get_sample_col(cohort2_maf)
    _require_columns(cohort1_maf, [cohort1_sample_col, "Hugo_Symbol"])
    _require_columns(cohort2_maf, [cohort2_sample_col, "Hugo_Symbol"])

    genes = sorted(
        set(cohort1_maf["Hugo_Symbol"].dropna())
        | set(cohort2_maf["Hugo_Symbol"].dropna())
    )
    c1_samples, cohort1_source = _resolve_sample_universe(
        cohort1_samples, cohort1_maf[cohort1_sample_col], "cohort1_samples"
    )
    c2_samples, cohort2_source = _resolve_sample_universe(
        cohort2_samples, cohort2_maf[cohort2_sample_col], "cohort2_samples"
    )
    _warn_comparison_pitfalls(
        [(cohort1_name, cohort1_maf), (cohort2_name, cohort2_maf)],
        undeclared=[
            argument
            for argument, samples in (
                ("cohort1_samples", cohort1_samples),
                ("cohort2_samples", cohort2_samples),
            )
            if samples is None
        ],
    )
    cohort1_sample_count = len(c1_samples)
    cohort2_sample_count = len(c2_samples)
    cohort1_gene_counts = (
        cohort1_maf.drop_duplicates(["Hugo_Symbol", cohort1_sample_col])
        .groupby("Hugo_Symbol")
        .size()
    )
    cohort2_gene_counts = (
        cohort2_maf.drop_duplicates(["Hugo_Symbol", cohort2_sample_col])
        .groupby("Hugo_Symbol")
        .size()
    )
    rows = []
    for gene in genes:
        cohort1_mutated = int(cohort1_gene_counts.get(gene, 0))
        cohort2_mutated = int(cohort2_gene_counts.get(gene, 0))
        if max(cohort1_mutated, cohort2_mutated) < min_mutated:
            continue
        cohort1_wildtype = cohort1_sample_count - cohort1_mutated
        cohort2_wildtype = cohort2_sample_count - cohort2_mutated
        odds_ratio, p_value = fisher_exact(
            [
                [cohort1_mutated, cohort1_wildtype],
                [cohort2_mutated, cohort2_wildtype],
            ]
        )
        (ci_low,), (ci_high,) = _odds_ratio_interval(
            cohort1_mutated, cohort1_wildtype, cohort2_mutated, cohort2_wildtype
        )
        rows.append(
            {
                "gene": gene,
                f"{cohort1_name}_mutated": cohort1_mutated,
                f"{cohort2_name}_mutated": cohort2_mutated,
                f"{cohort1_name}_denominator": cohort1_sample_count,
                f"{cohort2_name}_denominator": cohort2_sample_count,
                f"{cohort1_name}_freq": (
                    cohort1_mutated / cohort1_sample_count
                    if cohort1_sample_count
                    else np.nan
                ),
                f"{cohort2_name}_freq": (
                    cohort2_mutated / cohort2_sample_count
                    if cohort2_sample_count
                    else np.nan
                ),
                "odds_ratio": odds_ratio,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": p_value,
            }
        )
    provenance = Provenance(
        analysis="compare_cohorts",
        parameters={
            "cohort1_name": cohort1_name,
            "cohort2_name": cohort2_name,
            "min_mutated": min_mutated,
            "cohort1_sample_count": cohort1_sample_count,
            "cohort2_sample_count": cohort2_sample_count,
            "cohort1_samples_source": cohort1_source,
            "cohort2_samples_source": cohort2_source,
            "confidence_level": 0.95,
        },
        inputs=table_inputs(cohort1_maf) + table_inputs(cohort2_maf),
        sample_universe=sample_universe(
            [f"{cohort1_name}:{s}" for s in c1_samples]
            + [f"{cohort2_name}:{s}" for s in c2_samples],
            source="maf_cohorts",
        ),
    )
    result = pd.DataFrame(rows)
    if result.empty:
        empty = pd.DataFrame(
            columns=[
                "gene",
                f"{cohort1_name}_mutated",
                f"{cohort2_name}_mutated",
                f"{cohort1_name}_freq",
                f"{cohort2_name}_freq",
                "odds_ratio",
                "p_value",
                "adjusted_p_value",
            ]
        )
        return attach_provenance(empty, provenance)
    result["adjusted_p_value"] = multipletests(result["p_value"], method="fdr_bh")[1]
    result = result.sort_values("adjusted_p_value")
    return attach_provenance(result, provenance)


_COMPARISON_NAME_PARAMETERS = {
    "compare_cohorts": ("cohort1", "cohort2", "cohort1_name", "cohort2_name"),
    "mutation_enrichment_test": ("group1", "group2", "group1", "group2"),
}
"""Per analysis: the two parameter prefixes and the two cohort-name parameters."""


def _compared_cohorts(compare_result: pd.DataFrame) -> list[dict] | None:
    """``[{"name", "n"}, ...]`` of both cohorts from the provenance record.

    ``n`` is ``None`` when the record holds no sample count. Column names are
    not used: a reordered table would swap the two sides.
    """
    record = get_provenance(compare_result)
    if not record or record["analysis"] not in _COMPARISON_NAME_PARAMETERS:
        return None
    parameters = record["parameters"]
    prefix1, prefix2, name1, name2 = _COMPARISON_NAME_PARAMETERS[record["analysis"]]
    return [
        {"name": str(parameters[name]), "n": parameters.get(f"{prefix}_sample_count")}
        for prefix, name in ((prefix1, name1), (prefix2, name2))
    ]


def _cohort_counts(data: pd.DataFrame, name: str):
    """``(mutated, denominator)`` columns of one cohort, or ``None``."""
    for mutated in (f"{name}_mutated", f"{name}_True"):
        if mutated not in data.columns:
            continue
        if f"{name}_denominator" in data.columns:
            return data[mutated], data[f"{name}_denominator"]
        if f"{name}_False" in data.columns:
            return data[mutated], data[mutated] + data[f"{name}_False"]
    return None


def _forest_rows(
    compare_result: pd.DataFrame, cohorts: list[dict] | None, top: int
) -> tuple[pd.DataFrame, float]:
    """``top`` genes by FDR with their intervals, and the confidence level.

    Missing ``ci_low`` / ``ci_high`` columns are computed from the 2 x 2 counts
    when the table has them, and are NaN otherwise.
    """
    data = pd.DataFrame(compare_result).copy()
    if "gene" not in data.columns and not pd.api.types.is_integer_dtype(data.index):
        data["gene"] = data.index  # mutation_enrichment_test keeps genes there
    missing_columns = sorted(
        {"gene", "odds_ratio", "adjusted_p_value"}.difference(data.columns)
    )
    if missing_columns:
        raise ValueError(
            "compare_result is missing required column(s): "
            f"{missing_columns}. Pass the DataFrame returned by "
            "table.mutation_enrichment_test(group_col, group1, group2) (genes in "
            "the index) or by maf.compare_cohorts(other) with cohort1_samples= "
            "and cohort2_samples= listing every profiled sample."
        )
    if data.empty:
        raise ValueError("compare_result is empty.")
    data = data.dropna(subset=["odds_ratio", "adjusted_p_value"])
    if data.empty:
        raise ValueError("No odds ratios available for plotting.")
    order = [c for c in ("adjusted_p_value", "p_value") if c in data.columns]
    data = data.sort_values(order, kind="stable").head(top)

    record = get_provenance(compare_result) or {"parameters": {}}
    confidence_level = float(record["parameters"].get("confidence_level", 0.95))
    if "confidence_level" in data.columns:
        confidence_level = float(data["confidence_level"].iloc[0])
    if not {"ci_low", "ci_high"} <= set(data.columns):
        data["ci_low"] = data["ci_high"] = np.nan
        counts = [_cohort_counts(data, cohort["name"]) for cohort in cohorts or []]
        if counts and None not in counts:
            (mutated1, n1), (mutated2, n2) = counts
            data["ci_low"], data["ci_high"] = _odds_ratio_interval(
                mutated1, n1 - mutated1, mutated2, n2 - mutated2, confidence_level
            )
    return data, confidence_level


def _forest_axis_edges(data: pd.DataFrame) -> tuple[float, float]:
    """x positions where open-ended intervals and 0 / inf ratios are drawn.

    The range covers the intervals, but reaches at most 10-fold past the most
    extreme estimate: one sparse gene would otherwise flatten all others.
    """

    def usable(column):
        values = data[column].to_numpy(dtype=float)
        return values[np.isfinite(values) & (values > 0)]

    odds_ratios = usable("odds_ratio")
    ci_low, ci_high = usable("ci_low"), usable("ci_high")
    # ci_low of an infinite ratio (ci_high of a zero one) must stay visible too.
    lowest = min([1.0, *odds_ratios, *ci_high])
    highest = max([1.0, *odds_ratios, *ci_low])
    low = min(0.5, max(min([lowest, *ci_low]), lowest / 10))
    high = max(2.0, min(max([highest, *ci_high]), highest * 10))
    # Markers of 0 / inf ratios sit outside everything finite.
    if data["odds_ratio"].eq(0).any():
        low /= 1.5
    if np.isinf(data["odds_ratio"]).any():
        high *= 1.5
    return low, high


def _label_odds_ratio_sides(fig, ax, cohorts: list[dict], *, resize: bool) -> None:
    """Name the favoured cohort on each side of the OR = 1 line.

    The names sit between the tick labels and the x-axis title. Widens the log
    x axis where needed so both fit inside it. Names wider than the axes are
    left out, with a warning that states the direction.
    """
    offset_points = 4
    cohort1, cohort2 = cohorts

    def described(cohort):
        return cohort["name"] + (f" (n={cohort['n']})" if cohort["n"] else "")

    labels = [
        ax.annotate(
            text,
            xy=(1, 0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(direction * offset_points, -20),
            textcoords="offset points",
            ha=alignment,
            va="top",
            fontsize=9,
            annotation_clip=False,
        )
        for text, direction, alignment in (
            (f"\u2190 higher in {described(cohort2)}", -1, "right"),
            (f"higher in {described(cohort1)} \u2192", 1, "left"),
        )
    ]
    for label in labels:
        label.set_in_layout(False)
    fig.draw_without_rendering()
    axes_width = ax.get_window_extent().width
    offset_pixels = offset_points * fig.dpi / 72.0
    left_share, right_share = (
        (label.get_window_extent().width + offset_pixels) / axes_width
        for label in labels
    )
    if left_share + right_share >= 1:
        for label in labels:
            label.remove()
        warnings.warn(
            "Cohort names do not fit below the plot, so the sides of OR = 1 are "
            f"not labelled: an odds ratio above 1 favours {cohort1['name']!r} "
            f"(right of the line), below 1 favours {cohort2['name']!r} (left). Pass "
            "a wider figsize, e.g. figsize=(12, 6), or use shorter names "
            "(cohort1_name/cohort2_name in compare_cohorts()).",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
        return
    ax.xaxis.labelpad = 20  # room for the names above the axis title
    if resize:
        fig.tight_layout()
    low, high = np.log10(ax.get_xlim())
    span = max(high - low, high / (1 - left_share), -low / (1 - right_share))
    ax.set_xlim(10 ** min(low, -left_share * span), 10 ** max(high, right_share * span))


def _add_forest_keys(fig, ax, handles, capped_handles, title: str) -> None:
    """Stack the legends between the axes and the title, clear of all data."""
    from matplotlib.legend import Legend
    from matplotlib.transforms import ScaledTranslation

    def height_inches(legend):
        fig.draw_without_rendering()
        return legend.get_window_extent().height / fig.dpi

    style_options = {
        "loc": "lower left",
        "fontsize": 8,
        "frameon": False,
        "borderaxespad": 0.2,
        "borderpad": 0.2,
        "columnspacing": 1.4,
    }

    def significance_key(column_count):
        key = Legend(
            ax,
            handles,
            [handle.get_label() for handle in handles],
            bbox_to_anchor=(0, 1),
            ncols=column_count,
            **style_options,
        )
        key.set_in_layout(False)
        ax.add_artist(key)
        return key

    key = significance_key(len(handles))
    fig.draw_without_rendering()
    if key.get_window_extent().width > ax.get_window_extent().width:
        key.remove()
        key = significance_key(1)
    height = height_inches(key)
    if capped_handles:
        above_key = ax.transAxes + ScaledTranslation(0, height, fig.dpi_scale_trans)
        capped_key = ax.legend(
            handles=capped_handles,
            bbox_to_anchor=(0, 1),
            bbox_transform=above_key,
            ncols=len(capped_handles),
            **style_options,
        )
        capped_key.set_in_layout(False)
        height += height_inches(capped_key)
    ax.set_title(title, pad=height * 72 + 6)


def plot_cohort_comparison_forest(
    compare_result: pd.DataFrame,
    top: int = 20,
    figsize: tuple[float, float] | None = None,
    *,
    alpha: float = 0.05,
    title: str | None = None,
    ax=None,
):
    """Draw cohort-comparison odds ratios with confidence intervals.

    An odds ratio above 1 (right of the dashed line) means the gene is mutated
    more often in the first cohort, below 1 in the second; both sides are
    labelled with the cohort names and sizes. Without a provenance record, or
    when the names are too long for ``figsize``, the plot is drawn without
    those labels, with a warning.

    Horizontal bars are the ``ci_low`` to ``ci_high`` interval of each gene
    (95% unless the table records another level). They are not adjusted for
    multiple testing, so a bar can miss 1 while the FDR stays above ``alpha``.
    A bar that runs past the axis, or has no finite end, ends in an arrow.

    Parameters
    ----------
    compare_result : pd.DataFrame
        Output of :meth:`MAF.compare_cohorts` or of
        :meth:`PivotTable.mutation_enrichment_test` (genes in the index).
        Genes that were not tested are left out.
    top : int, default 20
        Number of genes to draw, lowest FDR first.
    figsize : tuple of float, optional
        Figure size in inches; by default the height follows the number of
        genes. Ignored when ``ax`` is given.
    alpha : float, default 0.05
        Genes with FDR below ``alpha`` are drawn filled, others hollow.
    title : str, optional
        Replaces the default title.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The new figure, or ``ax`` when it was given. What was drawn is recorded
        in its ``pymaftools_summary`` attribute.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from . import style

    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")
    if top < 1:
        raise ValueError(f"top must be at least 1, got {top!r}.")
    cohorts = _compared_cohorts(compare_result)
    data, confidence_level = _forest_rows(compare_result, cohorts, top)
    for cohort in cohorts or []:
        counts = _cohort_counts(data, cohort["name"])
        if counts is not None:  # an observation mask gives genes their own n
            fewest, most = int(counts[1].min()), int(counts[1].max())
            cohort["n"] = fewest if fewest == most else f"{fewest}\u2013{most}"

    data = data.iloc[::-1]  # the lowest FDR ends up on top
    rows = np.arange(len(data))
    odds_ratio = data["odds_ratio"].to_numpy(dtype=float)
    significant = data["adjusted_p_value"].lt(alpha).to_numpy()
    ci_low = data["ci_low"].to_numpy(dtype=float)
    ci_high = data["ci_high"].to_numpy(dtype=float)
    has_interval = ~(np.isnan(ci_low) | np.isnan(ci_high))
    low_edge, high_edge = _forest_axis_edges(data)
    line_colors = np.where(significant, style.ACCENT, style.MUTED)
    face_colors = np.where(significant, style.ACCENT, "white")

    standalone = ax is None
    if standalone:
        if figsize is None:
            figsize = (7.5, max(3.0, 1.8 + 0.28 * len(data)))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.hlines(
        rows[has_interval],
        ci_low[has_interval].clip(low_edge, high_edge),
        ci_high[has_interval].clip(low_edge, high_edge),
        colors=line_colors[has_interval],
        linewidth=1.6,
        zorder=2,
    )
    is_zero, is_infinite = odds_ratio == 0, np.isinf(odds_ratio)
    # The triangle of a 0 / inf ratio already points the way of its interval.
    open_low = has_interval & (ci_low < low_edge) & ~is_zero
    open_high = has_interval & (ci_high > high_edge) & ~is_infinite
    for is_open, edge, marker in (
        (open_low, low_edge, "<"),
        (open_high, high_edge, ">"),
    ):
        ax.scatter(
            np.full(is_open.sum(), edge),
            rows[is_open],
            marker=marker,
            c=line_colors[is_open],
            s=22,
            linewidths=0,
            zorder=2,
        )
    capped_handles = []
    finite = ~(is_zero | is_infinite)
    for drawn, position, marker, label in (
        (finite, odds_ratio, "o", None),
        (is_zero, np.full(len(data), low_edge), "<", "OR = 0 (capped)"),
        (is_infinite, np.full(len(data), high_edge), ">", "OR = inf (capped)"),
    ):
        if not drawn.any():
            continue
        ax.scatter(
            position[drawn],
            rows[drawn],
            marker=marker,
            facecolors=face_colors[drawn],
            edgecolors=line_colors[drawn],
            linewidths=1.3,
            s=48,
            zorder=3,
            label=label,
        )
        if label:
            capped_handles.append(
                Line2D([], [], marker=marker, linestyle="", label=label)
            )
            capped_handles[-1].set(
                markerfacecolor="white", markeredgecolor=style.SPINE_COLOR
            )
    ax.axvline(1, color=style.SPINE_COLOR, linestyle="--", linewidth=1, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(low_edge / 1.1, high_edge * 1.1)
    ax.set_ylim(-0.7, len(data) - 0.3)
    style.style_axes(ax)
    ax.set_yticks(rows, [str(gene) for gene in data["gene"]], fontstyle="italic")

    fdr_axis = ax.secondary_yaxis("right")
    fdr_axis.set_yticks(
        rows,
        [f"{p:.3f}" if p >= 0.001 else f"{p:.0e}" for p in data["adjusted_p_value"]],
    )
    fdr_axis.tick_params(length=0, labelsize=8, labelcolor=style.TEXT_COLOR)
    fdr_axis.spines["right"].set_visible(False)
    # A column header: level with the top of the axes, above the first value.
    fdr_axis.set_ylabel(
        "FDR", fontsize=8, color=style.TEXT_COLOR, rotation=0, ha="left", va="bottom"
    )
    fdr_axis.yaxis.set_label_coords(1.01, 1.0, transform=ax.transAxes)

    interval_name = f"{confidence_level * 100:g}% CI"
    ci_drawn = bool(has_interval.any())
    ax.set_xlabel(
        f"Odds ratio ({interval_name}, log scale)"
        if ci_drawn
        else "Odds ratio (log scale)"
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="-" if ci_drawn else "",
            color=color,
            markerfacecolor=face,
            label=label,
        )
        for color, face, label in (
            (style.ACCENT, style.ACCENT, f"FDR < {alpha:g}"),
            (style.MUTED, "white", f"FDR \u2265 {alpha:g}"),
        )
    ]
    if open_low.any() or open_high.any():
        handles.append(
            Line2D(
                [],
                [],
                marker=">",
                linestyle="",
                markersize=5,
                color=style.SPINE_COLOR,
                label="CI continues past the axis",
            )
        )
    if title is None:
        title = "Differentially Mutated Genes"
    _add_forest_keys(fig, ax, handles, capped_handles, title)
    if standalone:
        fig.tight_layout()
    if cohorts:
        _label_odds_ratio_sides(fig, ax, cohorts, resize=standalone)
    else:
        warnings.warn(
            "compare_result records no cohort names, so the sides of OR = 1 are "
            "not labelled. Pass the DataFrame returned by "
            "table.mutation_enrichment_test(...) or maf.compare_cohorts(other, "
            "cohort1_name=..., cohort2_name=...) itself; its names are lost, for "
            "example, when it is reloaded from CSV.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
    low, high = np.log10(ax.get_xlim())
    ax.xaxis.set_major_locator(
        LogLocator(subs=(1.0, 2.0, 5.0) if high - low < 3 else (1.0,), numticks=20)
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())

    genes = [str(gene) for gene in data["gene"]][::-1]
    extreme_count = int((is_zero | is_infinite).sum())
    summary = {
        "plot_type": "cohort_comparison_forest",
        "genes": genes,
        "n_genes": len(genes),
        "alpha": alpha,
        "n_significant": int(significant.sum()),
        "significant_genes": [
            gene for gene, passed in zip(genes, significant[::-1]) if passed
        ],
        "ci_drawn": ci_drawn,
        "confidence_level": confidence_level if ci_drawn else None,
        "n_ci_past_axis": int((open_low | open_high).sum()),
        "n_infinite_or_zero_odds_ratio": extreme_count,
        "cohorts": cohorts,
        "warnings": _forest_summary_warnings(
            compare_result, alpha, ci_drawn, significant.any(), extreme_count
        ),
    }
    ax.pymaftools_summary = summary
    if standalone:
        fig.pymaftools_summary = summary
        return fig
    return ax


def _forest_summary_warnings(
    compare_result: pd.DataFrame,
    alpha: float,
    ci_drawn: bool,
    any_significant: bool,
    extreme_count: int,
) -> list[str]:
    """Reading hints for the forest plot's ``pymaftools_summary``."""
    found = []
    parameters = (get_provenance(compare_result) or {}).get("parameters", {})
    if "maf_events" in (
        parameters.get("cohort1_samples_source"),
        parameters.get("cohort2_samples_source"),
    ):
        found.append(
            "cohort sizes count only samples with rows in the MAF; pass "
            "cohort1_samples/cohort2_samples to compare_cohorts() to include "
            "samples without mutations"
        )
    if not ci_drawn:
        found.append(
            "no confidence intervals: the table has neither ci_low/ci_high nor "
            "the counts to compute them"
        )
    if not any_significant:
        found.append(f"no gene drawn reaches FDR < {alpha:g}")
    if extreme_count:
        found.append(
            f"{extreme_count} gene(s) have an odds ratio of 0 or infinity (a zero "
            "cell, usually sparse counts); do not read them as strong effects"
        )
    return found


plot_forest = plot_cohort_comparison_forest


# --------------------------------------------------------------------------- #
#  MAF overview dashboard primitives (each draws on a given ax; the accessor /
#  overview composes them). Colours come from ColorManager's fixed palettes.
# --------------------------------------------------------------------------- #


def _functional_series(maf: pd.DataFrame) -> pd.Series:
    """Map ``Variant_Classification`` to a coarse functional group."""
    from .ColorManager import ColorManager

    return maf["Variant_Classification"].map(
        lambda c: ColorManager.FUNCTIONAL_GROUP.get(c, "Other")
    )


def _functional_order(present) -> list[str]:
    from .ColorManager import ColorManager

    return [g for g in ColorManager.FUNCTIONAL_ORDER if g in set(present)]


def summary_stats(
    maf: pd.DataFrame, samples: Iterable[object] | SampleManifest | None = None
) -> dict:
    """Cohort-level summary numbers for the overview header (no plotting).

    ``samples`` lists every profiled sample (IDs or a ``SampleManifest``), so
    that samples without mutations count in ``samples`` and, as zero, in
    ``median_per_sample``. Without it only samples with rows in ``maf`` count.

    A variant annotated to several genes counts once, except in
    ``genes_mutated``, which counts every gene.
    """
    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Hugo_Symbol", "Variant_Classification"])
    variants = maf[~repeated_variants(maf)]
    universe, _ = _resolve_sample_universe(samples, maf[sample_col], "samples")
    per_sample = variants.groupby(sample_col).size().reindex(universe, fill_value=0)
    func = _functional_series(variants)
    stats = {
        "samples": int(len(universe)),
        "genes_mutated": int(maf["Hugo_Symbol"].nunique()),
        "variants": int(len(variants)),
        "median_per_sample": float(per_sample.median()) if len(per_sample) else 0.0,
        "missense_fraction": float((func == "Missense").mean()) if len(func) else 0.0,
    }
    if "Variant_Type" in maf.columns:
        stats["snv_fraction"] = float(variants["Variant_Type"].eq("SNP").mean())
    try:
        titv = summarize_titv(maf).sum()
        ti = titv.get("C>T", 0) + titv.get("T>C", 0)
        tv = titv.sum() - ti
        stats["titv_ratio"] = float(ti / tv) if tv else float("nan")
    except (ValueError, KeyError):
        pass
    return stats


def plot_sample_burden(
    maf: pd.DataFrame, ax=None, figsize=(12, 4), show_sample_labels: bool | None = None
):
    """Per-sample mutation burden, stacked by functional consequence and sorted
    by total burden, with a median line. A variant annotated to several genes
    counts once."""
    from .ColorManager import ColorManager
    from . import style

    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Variant_Classification"])
    maf = maf[~repeated_variants(maf)]
    func = _functional_series(maf)
    burden = pd.crosstab(maf[sample_col], func)
    order = _functional_order(burden.columns)
    burden = burden[order]
    burden = burden.loc[burden.sum(axis=1).sort_values(ascending=False).index]

    standalone = ax is None
    legend_ax = None
    if standalone:
        fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=0.16)
    burden.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=1.0,
        legend=False,
        color=[ColorManager.FUNCTIONAL_CMAP[g] for g in order],
    )
    median = burden.sum(axis=1).median()
    ax.axhline(median, color=style.SPINE_COLOR, linestyle="--", linewidth=1)
    ax.text(
        len(burden) - 0.5,
        median,
        f"median {median:.0f} ",
        va="bottom",
        ha="right",
        fontsize=11,
        color=style.SPINE_COLOR,
    )
    ax.set_title("Mutation burden per sample")
    ax.set_xlabel(f"sample (n={len(burden)}, sorted)")
    ax.set_ylabel("variants")
    ax.margins(x=0.005)
    style.style_axes(ax)
    style.apply_sample_xticklabels(ax, burden.index, show=show_sample_labels)
    if standalone:
        style.draw_legend_cards(
            legend_ax,
            {"Consequence": {g: ColorManager.FUNCTIONAL_CMAP[g] for g in order}},
        )
        return ax.figure
    return ax


def plot_mutation_composition(maf: pd.DataFrame, ax=None, figsize=(8, 4)):
    """Nested composition: one bar per ``Variant_Type`` (SNP/DEL/INS), stacked by
    functional consequence — variant level + consequence level in one panel. A
    variant annotated to several genes counts once."""
    from .ColorManager import ColorManager
    from . import style

    _require_columns(maf, ["Variant_Type", "Variant_Classification"])
    maf = maf[~repeated_variants(maf)]
    func = _functional_series(maf)
    comp = pd.crosstab(maf["Variant_Type"], func)
    order = _functional_order(comp.columns)
    comp = comp[order]
    comp = comp.loc[comp.sum(axis=1).sort_values(ascending=False).index]

    standalone = ax is None
    legend_ax = None
    if standalone:
        fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=0.2)
    comp.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=0.7,
        legend=False,
        color=[ColorManager.FUNCTIONAL_CMAP[g] for g in order],
    )
    ax.set_title("Mutation composition")
    ax.set_xlabel("variant type")
    ax.set_ylabel("variants")
    ax.tick_params(axis="x", labelrotation=0)
    style.style_axes(ax)
    if standalone:
        style.draw_legend_cards(
            legend_ax,
            {"Consequence": {g: ColorManager.FUNCTIONAL_CMAP[g] for g in order}},
        )
        return ax.figure
    return ax


def plot_snv_spectrum(maf: pd.DataFrame, ax=None, figsize=(7, 4)):
    """Cohort-aggregate six-class SNV substitution spectrum (proportions), with
    the Ti/Tv ratio annotated."""
    import matplotlib.pyplot as plt

    from .ColorManager import ColorManager
    from . import style

    counts = summarize_titv(maf).sum()
    if counts.sum() == 0:
        raise ValueError("No SNP substitutions available for SNV spectrum.")
    prop = counts / counts.sum()
    ti = counts.get("C>T", 0) + counts.get("T>C", 0)
    tv = counts.sum() - ti
    titv_label = f"{ti / tv:.2f}" if tv else "N/A (no Tv)"

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
    ax.bar(
        BASE_CHANGE_ORDER,
        [prop.get(c, 0) for c in BASE_CHANGE_ORDER],
        color=[ColorManager.TITV_CMAP[c] for c in BASE_CHANGE_ORDER],
        width=0.8,
    )
    ax.set_title(f"SNV spectrum  (Ti/Tv = {titv_label})")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, max(0.05, float(prop.max()) * 1.15))
    style.style_axes(ax)
    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax


def plot_gene_recurrence(maf: pd.DataFrame, ax=None, figsize=(7, 4)):
    """Gene recurrence structure: how many genes are mutated in N samples
    (long-tail private vs recurrent driver structure)."""
    import matplotlib.pyplot as plt

    from . import style

    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Hugo_Symbol"])
    gene_samples = (
        maf.drop_duplicates(["Hugo_Symbol", sample_col]).groupby("Hugo_Symbol").size()
    )
    recurrence = gene_samples.value_counts().sort_index()

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
    ax.bar(recurrence.index, recurrence.values, color=style.ACCENT, width=0.8)
    ax.set_yscale("log")
    ax.set_title("Gene recurrence")
    ax.set_xlabel("samples mutated")
    ax.set_ylabel("genes (log)")
    style.style_axes(ax)
    if standalone:
        ax.figure.tight_layout()
        return ax.figure
    return ax


def plot_top_genes(maf: pd.DataFrame, ax=None, top: int = 10, figsize=(7, 4)):
    """Top recurrently-mutated genes as horizontal bars, stacked by functional
    consequence (shares the overview's Consequence palette/legend)."""
    from .ColorManager import ColorManager
    from . import style

    sample_col = _get_sample_col(maf)
    _require_columns(maf, [sample_col, "Hugo_Symbol", "Variant_Classification"])
    n_samples = maf[sample_col].nunique()
    ranked = (
        maf.drop_duplicates(["Hugo_Symbol", sample_col])
        .groupby("Hugo_Symbol")
        .size()
        .sort_values(ascending=False)
        .head(top)
    )
    genes = ranked.index
    sub = maf[maf["Hugo_Symbol"].isin(genes)].copy()
    sub["_func"] = _functional_series(sub)
    mat = pd.crosstab(sub["Hugo_Symbol"], sub["_func"]).reindex(genes).fillna(0)
    order = _functional_order(mat.columns)
    mat = mat[order].iloc[::-1]  # highest-ranked gene on top

    standalone = ax is None
    legend_ax = None
    if standalone:
        fig, ax, legend_ax = style.fig_with_legend(figsize, legend_width=0.2)
    mat.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        width=0.75,
        legend=False,
        color=[ColorManager.FUNCTIONAL_CMAP[g] for g in order],
    )
    # Frequency label (% of samples mutated) at the end of each bar.
    for gene, y in zip(mat.index, range(len(mat))):
        freq = ranked[gene] / n_samples if n_samples else 0
        ax.text(
            mat.loc[gene].sum(),
            y,
            f"  {freq * 100:.0f}%",
            va="center",
            ha="left",
            fontsize=10,
            color=style.TEXT_COLOR,
        )
    total_genes = maf["Hugo_Symbol"].nunique()
    ax.set_title(f"Top {len(genes)} of {total_genes:,} mutated genes")
    ax.set_xlabel("variants")
    ax.margins(x=0.12)
    style.style_axes(ax)
    if standalone:
        style.draw_legend_cards(
            legend_ax,
            {"Consequence": {g: ColorManager.FUNCTIONAL_CMAP[g] for g in order}},
        )
        return ax.figure
    return ax


def plot_overview(
    maf: pd.DataFrame,
    figsize=(15, 10),
    *,
    samples: Iterable[object] | SampleManifest | None = None,
):
    """MAF-only overview dashboard: a summary header plus complementary panels
    at the sample / variant / nucleotide / gene levels, composed from the
    primitives above. Colours/legend come from ColorManager's fixed palettes.

    ``samples`` lists every profiled sample (IDs or a ``SampleManifest``); the
    header then counts samples without mutations too. The burden panel draws
    mutated samples only and says how many of the total they are."""
    import matplotlib.pyplot as plt

    from .ColorManager import ColorManager
    from . import style

    _require_columns(maf, ["Variant_Classification", "Hugo_Symbol"])
    stats = summary_stats(maf, samples=samples)

    # Bump the base font sizes — this is a large multi-panel figure, so the
    # matplotlib defaults read too small.
    rc = {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            2,
            4,
            height_ratios=[1.0, 1.0],
            # composition is 3 vertical bars -> narrower; top_genes spans the
            # right two cells (widest) so its horizontal bars get room.
            width_ratios=[0.55, 0.95, 0.95, 0.55],
            hspace=0.38,
            wspace=0.4,
            top=0.86,
            bottom=0.09,
            left=0.06,
            right=0.99,
        )
        burden_ax = fig.add_subplot(gs[0, 0:3])
        plot_sample_burden(maf, ax=burden_ax, show_sample_labels=False)
        mutated_sample_count = maf[_get_sample_col(maf)].nunique()
        if mutated_sample_count < stats["samples"]:
            burden_ax.set_xlabel(
                f"mutated sample (n={mutated_sample_count} of {stats['samples']}, "
                "sorted)"
            )
        plot_mutation_composition(maf, ax=fig.add_subplot(gs[1, 0]))
        plot_snv_spectrum(maf, ax=fig.add_subplot(gs[1, 1]))
        plot_top_genes(maf, ax=fig.add_subplot(gs[1, 2:4]), top=10)

        # Top-right corner: shared Consequence legend, filling the white triangle
        # left by the burden plot's sorted taper (each panel annotates its own
        # numbers; cohort-level numbers go in the subtitle).
        legend_ax = fig.add_subplot(gs[0, 3])
        legend_ax.axis("off")
        func_present = _functional_order(_functional_series(maf).unique())
        style.draw_legend_cards(
            legend_ax,
            {"Consequence": {g: ColorManager.FUNCTIONAL_CMAP[g] for g in func_present}},
        )

        # Title + cohort headline subtitle (full width -> never clipped).
        subtitle = (
            f"{stats['samples']} samples  ·  {stats['variants']:,} variants  ·  "
            f"{stats['genes_mutated']:,} genes mutated"
        )
        if "snv_fraction" in stats:
            subtitle += f"  ·  {stats['snv_fraction'] * 100:.0f}% SNV"
        fig.suptitle(
            "MAF Overview",
            fontsize=16,
            fontweight="semibold",
            x=0.06,
            ha="left",
            y=0.97,
        )
        fig.text(0.06, 0.915, subtitle, fontsize=11, ha="left", color=style.TEXT_COLOR)
    return fig
