"""Plot accessor for MAF objects."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NoReturn

from .BasePlot import raise_accessor_not_callable

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from ..core.SampleManifest import SampleManifest


class MafPlot:
    """MAF-level plotting and comparison namespace."""

    def __init__(self, maf):
        self.maf = maf

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise_accessor_not_callable(self, "maf")

    def titv(
        self,
        fraction: bool = True,
        figsize: tuple[float, float] = (10, 5),
        show_sample_labels: bool | None = None,
        *,
        shorten_labels: bool = True,
        ax: Axes | None = None,
        save_path: str | os.PathLike | None = None,
        dpi: int = 300,
    ):
        """Draw per-sample substitution composition with Ti/Tv ratios.

        See :func:`~pymaftools.plot.wes.plot_titv` for the parameters.
        """
        from .wes import plot_titv

        return plot_titv(
            self.maf,
            fraction=fraction,
            figsize=figsize,
            show_sample_labels=show_sample_labels,
            shorten_labels=shorten_labels,
            ax=ax,
            save_path=save_path,
            dpi=dpi,
        )

    def rainfall(self, **kwargs):
        """Draw an inter-mutation distance rainfall plot."""
        from .wes import plot_rainfall

        return plot_rainfall(self.maf, **kwargs)

    def vaf(
        self,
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

        ``top=10`` or ``genes=["TP53", "KRAS"]`` draws one strip with a median
        bar per gene. See :func:`~pymaftools.plot.wes.plot_vaf` for the
        parameters.
        """
        from .wes import plot_vaf

        return plot_vaf(
            self.maf,
            vaf_col=vaf_col,
            by=by,
            figsize=figsize,
            genes=genes,
            top=top,
            ax=ax,
            save_path=save_path,
            dpi=dpi,
        )

    def compare_cohorts(
        self,
        other,
        cohort1_name: str | None = None,
        cohort2_name: str | None = None,
        min_mutated: int = 1,
        *,
        cohort1_samples: Iterable[object] | SampleManifest | None = None,
        cohort2_samples: Iterable[object] | SampleManifest | None = None,
        name1: str | None = None,
        name2: str | None = None,
    ):
        """Deprecated alias for :meth:`~pymaftools.core.MAF.MAF.compare_cohorts`.

        ``odds_ratio`` above 1 means the gene is mutated more often in this
        cohort than in ``other``.

        .. deprecated:: 0.6.0
            Use :meth:`MAF.compare_cohorts`.
        """
        from .._deprecation import warn_deprecated

        warn_deprecated("MAF.plot.compare_cohorts()", "MAF.compare_cohorts()")
        return self.maf.compare_cohorts(
            other,
            cohort1_name=cohort1_name,
            cohort2_name=cohort2_name,
            min_mutated=min_mutated,
            cohort1_samples=cohort1_samples,
            cohort2_samples=cohort2_samples,
            name1=name1,
            name2=name2,
        )

    def forest(
        self,
        compare_result: pd.DataFrame,
        top: int = 20,
        figsize: tuple[float, float] | None = None,
        *,
        alpha: float = 0.05,
        title: str | None = None,
        ax: Axes | None = None,
    ):
        """Draw per-gene odds ratios with confidence intervals.

        ``odds_ratio`` above 1 (right of the dashed line) favours the first
        cohort, i.e. the MAF ``compare_cohorts`` was called on (or ``group1``
        of ``mutation_enrichment_test``); below 1 the other. Both sides are
        labelled with the cohort names and sizes.

        Parameters
        ----------
        compare_result : pd.DataFrame
            Output of :meth:`MAF.compare_cohorts` or
            :meth:`PivotTable.mutation_enrichment_test`.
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
            The new figure, or ``ax`` when it was given.
        """
        from .wes import plot_cohort_comparison_forest

        return plot_cohort_comparison_forest(
            compare_result,
            top=top,
            figsize=figsize,
            alpha=alpha,
            title=title,
            ax=ax,
        )

    # --- MAF-only overview dashboard + its primitives -------------------- #

    def overview(
        self,
        figsize: tuple[float, float] = (15, 10),
        *,
        samples: Iterable[object] | SampleManifest | None = None,
    ):
        """Composite MAF-only overview dashboard (summary header + sample /
        variant / nucleotide / gene panels).

        ``samples`` lists every profiled sample (IDs or a ``SampleManifest``),
        so the header also counts samples without mutations.
        """
        from .wes import plot_overview

        return plot_overview(self.maf, figsize=figsize, samples=samples)

    def summary_stats(self):
        """Deprecated alias for :meth:`~pymaftools.core.MAF.MAF.summary_stats`.

        .. deprecated:: 0.6.0
            Use :meth:`MAF.summary_stats`.
        """
        from .._deprecation import warn_deprecated

        warn_deprecated("MAF.plot.summary_stats()", "MAF.summary_stats()")
        return self.maf.summary_stats()

    def sample_burden(self, **kwargs):
        """Per-sample mutation burden stacked by functional consequence."""
        from .wes import plot_sample_burden

        return plot_sample_burden(self.maf, **kwargs)

    def mutation_composition(self, **kwargs):
        """Nested Variant_Type x consequence composition."""
        from .wes import plot_mutation_composition

        return plot_mutation_composition(self.maf, **kwargs)

    def snv_spectrum(self, **kwargs):
        """Cohort SNV six-class spectrum with Ti/Tv."""
        from .wes import plot_snv_spectrum

        return plot_snv_spectrum(self.maf, **kwargs)

    def gene_recurrence(self, **kwargs):
        """Gene recurrence structure (private vs recurrent)."""
        from .wes import plot_gene_recurrence

        return plot_gene_recurrence(self.maf, **kwargs)

    def top_genes(self, **kwargs):
        """Top recurrently-mutated genes, stacked by functional consequence."""
        from .wes import plot_top_genes

        return plot_top_genes(self.maf, **kwargs)

    def lollipop(self, gene, *, transcript=None, protein_domains_path=None, **kwargs):
        """Build a :class:`~pymaftools.plot.LollipopPlot.LollipopPlot` for one gene.

        One-call entry point that wires the MAF's ``get_protein_info`` (mutation
        positions / counts + protein length) and ``get_domain_info`` (domain
        annotations) into a ready-to-draw lollipop. Draw it with ``.plot()``.

        Parameters
        ----------
        gene : str
            Hugo gene symbol to plot.
        transcript : str, optional
            Transcript to draw when the gene is annotated on several, e.g.
            ``"ENST00000320301"``. See
            :meth:`~pymaftools.core.MAF.MAF.get_protein_info` for the choice
            made without it. The ID used is shown on the x-axis, and the
            number of mutations it leaves out above the plot.
        protein_domains_path : str, os.PathLike, or None, default None
            Path to a protein domains CSV; ``None`` uses the bundled dataset.
        **kwargs
            Forwarded to :class:`LollipopPlot` (e.g. ``label_domains``,
            ``label_top_n``, ``config``, ``domain_label_map``,
            ``mutation_label_map``).

        Raises
        ------
        ValueError
            If the MAF has no usable ``Protein_position`` data for ``gene``, or
            the gene is on several transcripts and none can be chosen (the
            message lists them).

        Examples
        --------
        >>> maf.plot.lollipop("TP53").plot()
        >>> maf.plot.lollipop("PCDH15", transcript="ENST00000320301").plot()
        >>> maf.plot.lollipop("KEAP1", label_top_n=10).plot()
        """
        from .LollipopPlot import LollipopPlot, resolve_lollipop_domains

        AA_length, mutations_data, transcript, left_out = self.maf._protein_info(
            gene, transcript
        )
        if AA_length is None and mutations_data:
            # cBioPortal / HGVSp-only inputs carry positions but no protein
            # length; take it from the domain table instead.
            AA_length = self.maf.infer_protein_length(
                gene,
                max(entry["position"] for entry in mutations_data),
                protein_domains_path,
            )
        if AA_length is None:
            genes = self.maf["Hugo_Symbol"] if "Hugo_Symbol" in self.maf else None
            if genes is not None and not genes.eq(gene).any():
                top = genes.value_counts().index[:10].tolist()
                raise ValueError(
                    f"Gene {gene!r} has no mutations in this MAF. Most mutated "
                    f"genes here: {top}."
                )
            raise ValueError(
                f"No protein-position data for {gene!r} in this MAF "
                "(needs Protein_position, HGVSp_Short or Protein_Change, and "
                "a protein length from 'pos/length' or the domain table)."
            )
        domains = resolve_lollipop_domains(
            self.maf, gene, AA_length, protein_domains_path=protein_domains_path
        )
        return LollipopPlot(
            protein_name=gene,
            protein_length=AA_length,
            domains=domains,
            mutations=mutations_data,
            transcript=transcript,
            mutations_left_out=left_out,
            **kwargs,
        )
