from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from .pivot_io import normalize_string_booleans, warn_string_booleans
from .PivotTable import PivotTable, _carry_inputs_attr

if TYPE_CHECKING:
    from ..plot.SmallVariationTablePlot import SmallVariationTablePlot


class SmallVariationTable(PivotTable):
    """
    Table for handling small variation (SNV/INDEL) data.

    Inherits from PivotTable and provides specific functionality for
    small variation analysis. The ``_constructor`` property ensures that
    pandas operations return SmallVariationTable objects.

    Wild-type cells are the boolean ``False``. Text cells ``"False"``/``"True"``,
    which ``pd.read_csv`` leaves in mixed columns, are converted to booleans
    with a warning. Use :meth:`read_tsv` to load a text matrix.
    """

    def __init__(
        self,
        data: Any = None,
        *args: Any,
        _normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(data, *args, **kwargs)
        if not _normalize or isinstance(data, SmallVariationTable):
            return
        normalized, converted_count = normalize_string_booleans(self)
        if converted_count == 0:
            return
        warn_string_booleans(converted_count, "SmallVariationTable")
        context = {name: getattr(self, name) for name in self._metadata}
        attrs = dict(self.attrs)
        super().__init__(normalized)
        for name, value in context.items():
            setattr(self, name, value)
        self.attrs.update(attrs)

    @property
    def _constructor(self):
        # pandas builds every derived frame through here. Skipping the text
        # scan keeps operations fast and lets ``astype(str)`` return text.
        def _new_constructor(*args, **kwargs):
            table = type(self)(*args, _normalize=False, **kwargs)
            table._copy_metadata(self)
            table._validate_metadata()
            return table

        return _new_constructor

    def _with_real_booleans(self, stacklevel: int = 3) -> "SmallVariationTable":
        """Return self, or a converted copy if text booleans were written later."""
        normalized, converted_count = normalize_string_booleans(self)
        if converted_count == 0:
            return self
        warn_string_booleans(
            converted_count, "SmallVariationTable", stacklevel=stacklevel
        )
        table = self._from_dataframe(
            normalized,
            self.feature_metadata,
            self.sample_metadata,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )
        _carry_inputs_attr(self, table)
        return table

    def to_binary_table(
        self,
        threshold: float | None = None,
        comparison: Literal["gt", "ge", "lt", "le", "abs_gt"] = "gt",
    ) -> PivotTable:
        """
        Convert to a boolean table where True marks a mutated cell.

        Same as :meth:`PivotTable.to_binary_table`, except that text
        ``"False"`` written into the table after construction is read as wild
        type, with a warning.
        """
        return PivotTable.to_binary_table(
            self._with_real_booleans(), threshold=threshold, comparison=comparison
        )

    @property
    def plot(self) -> "SmallVariationTablePlot":
        """Access mutation-specific plotting plus the shared plotters."""
        from ..plot.SmallVariationTablePlot import SmallVariationTablePlot

        return SmallVariationTablePlot(self)

    # Gene-level annotation columns — taken from first mutation per gene
    _GENE_LEVEL_COLS = [
        "Entrez_Gene_Id",
        "Gene",
        "BIOTYPE",
        "TRANSCRIPT_STRAND",
        "HGNC_ID",
        "RefSeq",
        "MANE",
        "APPRIS",
    ]

    # Mutation-level columns that need aggregation to gene level
    _GENE_LEVEL_AGG = {
        "hotspot": lambda s: (s == "Y").any(),
        "COSMIC": lambda s: s.notna().any(),
        "IMPACT": lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA,
        "GENE_PHENO": lambda s: pd.to_numeric(s, errors="coerce").eq(1).any(),
    }

    @classmethod
    def _aggregate_gene_level_metadata(cls, frame: pd.DataFrame) -> pd.DataFrame:
        """Aggregate mutation annotations by the gene labels in ``frame.index``."""
        groups = frame.groupby(level=0, sort=True).size().index
        aggregated = pd.DataFrame(index=groups)
        for column, aggregate in cls._GENE_LEVEL_AGG.items():
            if column not in frame.columns:
                continue
            values = frame[column]
            if column == "hotspot":
                result = values.eq("Y").groupby(level=0, sort=True).any()
            elif column == "COSMIC":
                result = values.notna().groupby(level=0, sort=True).any()
            elif column == "GENE_PHENO":
                result = (
                    pd.to_numeric(values, errors="coerce")
                    .eq(1)
                    .groupby(level=0, sort=True)
                    .any()
                )
            else:
                result = values.groupby(level=0, sort=True).agg(aggregate)
            aggregated[column] = result
        return aggregated

    def to_gene_level(self) -> "SmallVariationTable":
        """
        Collapse mutation-level SmallVariationTable to gene-level.

        The data matrix is collapsed by Hugo_Symbol using
        :meth:`MAF.merge_mutations` logic (Multi_Hit for multiple hits).
        feature_metadata gene-level annotation columns are taken from the
        first mutation per gene; mutation-level columns are aggregated.

        Returns
        -------
        SmallVariationTable
            Gene × sample matrix with gene-level feature_metadata.
        """
        from .MAF import MAF

        if "Hugo_Symbol" not in self.feature_metadata.columns:
            raise ValueError(
                "feature_metadata must contain 'Hugo_Symbol'. "
                "Run to_mutation_table() before to_gene_level()."
            )

        gene_col = self.feature_metadata["Hugo_Symbol"]

        # Collapse data matrix: group rows by gene, apply merge_mutations per sample
        gene_matrix = (
            self._with_real_booleans()
            .groupby(gene_col)
            .agg(lambda col: MAF.merge_mutations(col))
        )
        result = SmallVariationTable(gene_matrix)
        result.sample_metadata = self.sample_metadata.copy()
        result.sample_manifest = (
            None if self.sample_manifest is None else self.sample_manifest.copy()
        )

        # Build gene-level feature_metadata
        fm = self.feature_metadata.copy()
        fm.index = gene_col

        # Gene-level cols: take first per gene
        present_gene_cols = [c for c in self._GENE_LEVEL_COLS if c in fm.columns]
        gene_fm = fm[present_gene_cols].groupby(level=0).first()

        aggregated = self._aggregate_gene_level_metadata(fm)
        gene_fm[aggregated.columns] = aggregated

        result.feature_metadata = gene_fm.reindex(result.index)
        if self.observation_mask is not None:
            from .ObservationMask import ObservationMask

            # Fails loudly if a site-level event is marked unobserved.
            self.observation_mask.calculate_feature_frequency(self)
            site_observed = self.observation_mask.to_frame()
            site_present = pd.DataFrame(self.to_binary_table()).astype(bool)
            site_observed.index = gene_col
            site_present.index = gene_col
            # A gene is observed if every site was observed (confirmed
            # wild-type) or any observed site is mutated (confirmed event).
            # all() alone marked a mutated gene unobserved when another site
            # was not covered, which downstream code rejects as impossible.
            all_sites_observed = site_observed.groupby(level=0, sort=False).all()
            any_observed_event = (
                (site_present & site_observed).groupby(level=0, sort=False).any()
            )
            result.observation_mask = ObservationMask(
                (all_sites_observed | any_observed_event).reindex(
                    index=result.index, columns=result.columns
                )
            )
        result._validate_metadata()
        return result

    def collapse_classes(
        self, mapping: dict[str, str] | None = None
    ) -> "SmallVariationTable":
        """
        Relabel variant classes as a few coarse groups.

        By default cells become ``Missense``, ``Truncating`` (nonsense,
        frameshift, ``Splice_Site``, ``Nonstop_Mutation``,
        ``Translation_Start_Site``) or ``In-frame``. Draw the result with
        ``table.plot.oncoplot(cmap="collapsed")``.

        Only labels change: wild-type cells stay as they are and every mutated
        cell stays mutated, so mutation frequencies are identical before and
        after. Three labels exist outside ``mapping``:

        - ``Multi_Hit`` is kept. It does not say which classes it holds; count
          them with ``maf.to_variant_class_counts()``.
        - ``Unknown`` (a mutation without a class) is kept.
        - Any other class, e.g. ``Silent`` or ``Splice_Region``, becomes
          ``Other``.

        Cells labelled ``Unknown`` or ``Other`` are reported in a warning with
        the count per class.

        Parameters
        ----------
        mapping : dict of str to str, optional
            ``{variant class: group}``, used instead of the default
            ``pymaftools.core.class_counts.COLLAPSED_GROUP``. An oncoplot picks
            a colour for groups its colour map does not name; to choose it, pass
            ``cmap=ColorManager.COLLAPSED_CMAP | {group: colour}``.

        Returns
        -------
        SmallVariationTable
            New table with the same rows, columns, metadata, observation mask
            and sample manifest.

        Raises
        ------
        ValueError
            If a group is not a non-empty name; a mutated cell cannot be turned
            into wild type here.

        Examples
        --------
        >>> collapsed = table.collapse_classes()
        >>> collapsed.plot.oncoplot(cmap="collapsed").main().render()

        >>> from pymaftools.core.class_counts import COLLAPSED_GROUP
        >>> table.collapse_classes(COLLAPSED_GROUP | {"Splice_Region": "Truncating"})
        """
        from .class_counts import COLLAPSED_GROUP

        mapping = COLLAPSED_GROUP if mapping is None else mapping
        unnamed = {
            variant_class: group
            for variant_class, group in mapping.items()
            if not isinstance(group, str) or group in ("", "False")
        }
        if unnamed:
            raise ValueError(
                f"mapping must give every class a group name, got {unnamed}. "
                "collapse_classes() cannot turn a mutation into wild type; to "
                "leave classes out, drop them before building the table with "
                "maf.filter_maf([...classes to keep]).to_gene_table()."
            )

        cells = pd.DataFrame(self).to_numpy(dtype=object, copy=True)
        mutated = self.to_binary_table().to_numpy()
        classes = pd.Series(cells[mutated], dtype=object)
        outside = classes[~classes.isin([*mapping, "Multi_Hit"])]
        if len(outside):
            warnings.warn(
                f"collapse_classes(): {len(outside)} mutated cell(s) have a class "
                f"outside the mapping: {outside.value_counts().to_dict()}. They "
                "stay mutated, labelled 'Other' ('Unknown' is kept). Add the "
                "classes to mapping=, or drop them before building the table "
                "with maf.filter_maf(maf.nonsynonymous_types).",
                UserWarning,
                stacklevel=2,
            )
        kept = {"Multi_Hit": "Multi_Hit", "Unknown": "Unknown"}
        groups = classes.map(kept | mapping)
        cells[mutated] = groups.where(groups.notna(), "Other").to_numpy()

        collapsed = self._from_dataframe(
            pd.DataFrame(cells, index=self.index, columns=self.columns),
            self.feature_metadata,
            self.sample_metadata,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )
        _carry_inputs_attr(self, collapsed)
        return collapsed
