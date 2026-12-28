from __future__ import annotations

import numpy as np
import pandas as pd
from .._deprecation import deprecated_alias, warn_deprecated
import os
import warnings
import re
from typing import TYPE_CHECKING
from .PivotTable import PivotTable

if TYPE_CHECKING:
    from ..plot.CopyNumberVariationTablePlot import CopyNumberVariationTablePlot

_CHROMOSOME_ORDER = [*(str(number) for number in range(1, 23)), "X", "Y"]
_ARM_ORDER = ["p", "q"]
_CYTOBAND_PATTERN = (
    r"^\s*(?:chr)?(?P<Chromosome>[0-9]{1,2}|X|Y)(?P<Arm>[pq])(?P<Band>\d+(?:\.\d+)?)"
)


def _parse_cytobands(cytobands: pd.Series) -> pd.DataFrame:
    """Split loci such as ``9p21.3`` or ``chr9p21.3`` into Chromosome/Arm/Band.

    Labels that are not a full locus (e.g. a bare ``21.3``) give missing values.
    """
    parsed = (
        cytobands.astype("string")
        .str.extract(_CYTOBAND_PATTERN, flags=re.IGNORECASE)
        .astype(object)
    )
    parsed["Chromosome"] = _normalize_chromosomes(parsed["Chromosome"])
    parsed["Arm"] = parsed["Arm"].str.lower()
    return parsed.where(parsed["Chromosome"].notna())


def _normalize_chromosomes(chromosomes: pd.Series) -> pd.Series:
    """Map ``chr9`` / ``9`` / ``9.0`` / ``chrx`` to ``9`` / ``X``; others to NaN."""
    names = (
        chromosomes.astype("string")
        .str.strip()
        .str.replace(r"^chr", "", case=False, regex=True)
        .str.replace(r"\.0$", "", regex=True)
        .str.upper()
        .astype(object)
    )
    return names.where(names.isin(_CHROMOSOME_ORDER))


class CopyNumberVariationTable(PivotTable):
    """
    Table for storing and manipulating copy number variation (CNV) data.

    Inherits from ``PivotTable`` and provides specialized methods for reading
    GISTIC output files, thresholding continuous copy number values, sorting
    by chromosomal position, clustering, and plotting CNV frequencies.

    The data matrix is oriented with genomic features (genes or chromosome
    arms) as rows and samples as columns.  Associated ``feature_metadata``
    and ``sample_metadata`` DataFrames carry annotation such as cytoband,
    chromosome, arm, thresholds, and sample type.

    See Also
    --------
    PivotTable : Base class providing generic pivot-table operations.
    """

    VALID_VALUE_SCALES: tuple[str, ...] = (
        "gistic_discrete",
        "absolute_cn",
        "log2_ratio",
    )
    """Recognised CNV value encodings for :attr:`value_scale`."""

    _metadata: list[str] = [*PivotTable._metadata, "_value_scale"]

    def __init__(
        self,
        data=None,
        *args,
        value_scale: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(data, *args, **kwargs)
        if value_scale is None and isinstance(data, CopyNumberVariationTable):
            value_scale = data.value_scale
        self.value_scale = value_scale

    @property
    def value_scale(self) -> str | None:
        """Encoding of numeric values: ``'gistic_discrete'``, ``'absolute_cn'``, ``'log2_ratio'``, or ``None``."""
        return getattr(self, "_value_scale", None)

    @value_scale.setter
    def value_scale(self, value: str | None) -> None:
        if value is not None and value not in self.VALID_VALUE_SCALES:
            raise ValueError(
                f"Invalid value_scale {value!r}. Expected one of "
                f"{list(self.VALID_VALUE_SCALES)} or None."
            )
        self._value_scale = value

    @property
    def plot(self) -> "CopyNumberVariationTablePlot":
        """Access CNV-specific plotting (e.g. ``band_ratio``) plus shared plots."""
        from ..plot.CopyNumberVariationTablePlot import CopyNumberVariationTablePlot

        return CopyNumberVariationTablePlot(self)

    def to_binary_table(
        self,
        threshold: float | None = None,
        comparison: str = "abs_gt",
        *,
        ploidy: str | pd.Series | None = None,
        sex: str | pd.Series | None = None,
        chrom_col: str | None = None,
    ) -> PivotTable:
        """Convert discrete GISTIC calls, integer absolute CN, or thresholded CNV values.

        Behaviour when ``threshold=None`` depends on :attr:`value_scale`:

        - ``'gistic_discrete'``: values in ``{-2, -1, 0, 1, 2}`` are events when
          ``!= 0`` (``0`` = diploid/neutral).
        - ``'absolute_cn'``: non-negative integer copy numbers (e.g. ASCAT3) are
          compared against a neutral copy-number baseline. By default this
          assumes a diploid autosomal baseline (``2``); pass ``ploidy`` (sample
          column, Series, or mapping) for non-diploid / whole-genome-doubled
          tumors (autosomal neutral = ``max(1, floor(ploidy + 0.5))`` using
          half-up rounding) and ``sex`` plus chromosome metadata (``chrom_col``
          or ``feature_metadata['chromosome']``) for sex-chromosome baselines
          (male chrX/chrY = ``max(1, floor(ploidy / 2 + 0.5))``, female chrX =
          ``max(1, floor(ploidy + 0.5))``, female chrY = ``0``). Note that
          pseudoautosomal region (PAR1/PAR2) genes on male chrX/chrY are
          normally diploid (CN=2) and should be handled separately if present.
          Fractional absolute CN requires an explicit ``threshold``.
        - ``'log2_ratio'``: always requires an explicit ``threshold``.
        - ``None`` (unspecified): ``{-2, -1, 0, 1, 2}`` containing at least one
          negative call is treated as GISTIC discrete (``!= 0``); ``{0, 1}``
          delegates to binary conversion; non-negative values containing ``2``
          (e.g. ``{0, 1, 2}``) raise ``ValueError`` because GISTIC (``0`` =
          neutral) and absolute CN (``2`` = diploid) have opposite semantics.
        """
        if ploidy is not None or sex is not None or chrom_col is not None:
            if threshold is not None or self.value_scale != "absolute_cn":
                raise ValueError(
                    "ploidy, sex, and chrom_col are only supported when "
                    "value_scale='absolute_cn' and threshold=None."
                )

        if threshold is None:
            numeric_columns = [
                column
                for column, dtype in self.dtypes.items()
                if pd.api.types.is_numeric_dtype(dtype)
                and not pd.api.types.is_bool_dtype(dtype)
            ]
            numeric_values = pd.unique(
                pd.DataFrame(self.loc[:, numeric_columns]).to_numpy().ravel()
            )
            numeric_values = numeric_values[pd.notna(numeric_values)]

            if len(numeric_values):
                scale = self.value_scale
                if scale == "absolute_cn":
                    numeric_arr = np.asarray(numeric_values, dtype=float)
                    if (
                        np.all(np.isfinite(numeric_arr))
                        and np.all(numeric_arr >= 0)
                        and np.all(np.isclose(numeric_arr, np.round(numeric_arr)))
                    ):
                        baseline = self._absolute_cn_neutral_baseline(
                            ploidy=ploidy,
                            sex=sex,
                            chrom_col=chrom_col,
                        )
                        binary_data = self.notna() & self.ne(baseline)
                        result = self._from_dataframe(
                            binary_data.astype(bool),
                            self.feature_metadata,
                            self.sample_metadata,
                            observation_mask=self.observation_mask,
                            sample_manifest=self.sample_manifest,
                        )
                        result.value_scale = None
                        return result
                    raise ValueError(
                        "Continuous absolute copy-number data requires an explicit "
                        "threshold, for example to_binary_table(threshold=2.5, "
                        "comparison='gt') or to_binary_table(threshold=1.5, "
                        "comparison='lt')."
                    )
                if scale == "log2_ratio":
                    raise ValueError(
                        "Log2-ratio CNV data requires an explicit threshold, "
                        "for example to_binary_table(threshold=0.3, "
                        "comparison='abs_gt')."
                    )
                if scale == "gistic_discrete":
                    if not set(numeric_values).issubset({-2, -1, 0, 1, 2}):
                        raise ValueError(
                            "Table marked value_scale='gistic_discrete' contains "
                            "values outside {-2, -1, 0, 1, 2}; pass an explicit "
                            "threshold=... or update table.value_scale."
                        )
                    binary_data = self.notna() & self.ne(0)
                    result = self._from_dataframe(
                        binary_data.astype(bool),
                        self.feature_metadata,
                        self.sample_metadata,
                        observation_mask=self.observation_mask,
                        sample_manifest=self.sample_manifest,
                    )
                    result.value_scale = None
                    return result

                # scale is None: infer only when unambiguous.
                val_set = set(numeric_values)
                if val_set.issubset({-2, -1, 0, 1, 2}) and not val_set.issubset({0, 1}):
                    if any(v < 0 for v in val_set):
                        binary_data = self.notna() & self.ne(0)
                        result = self._from_dataframe(
                            binary_data.astype(bool),
                            self.feature_metadata,
                            self.sample_metadata,
                            observation_mask=self.observation_mask,
                            sample_manifest=self.sample_manifest,
                        )
                        result.value_scale = None
                        return result
                    display_values = [
                        v.item() if hasattr(v, "item") else v for v in sorted(val_set)
                    ]
                    raise ValueError(
                        f"Ambiguous non-negative CNV values {display_values} with "
                        "value_scale=None: these could be GISTIC discrete calls "
                        "(0 = neutral, 2 = amplification) or absolute copy numbers "
                        "(2 = diploid, 0 = homozygous deletion). Set "
                        "table.value_scale = 'gistic_discrete' or 'absolute_cn', "
                        "or call to_binary_table(threshold=..., comparison=...) "
                        "explicitly."
                    )

        result = super().to_binary_table(threshold=threshold, comparison=comparison)
        if isinstance(result, CopyNumberVariationTable):
            result.value_scale = None
        return result

    def _absolute_cn_neutral_baseline(
        self,
        *,
        ploidy: str | pd.Series | None = None,
        sex: str | pd.Series | None = None,
        chrom_col: str | None = None,
    ) -> pd.DataFrame:
        """Compute expected neutral integer copy number per (feature, sample)."""
        resolved_chrom_col = chrom_col
        if resolved_chrom_col is not None:
            if resolved_chrom_col not in self.feature_metadata.columns:
                raise ValueError(
                    f"chrom_col={resolved_chrom_col!r} not found in feature_metadata; "
                    f"available columns: {list(self.feature_metadata.columns)}."
                )
        else:
            for candidate in ("chromosome", "Chromosome", "chr", "chrom"):
                if candidate in self.feature_metadata.columns:
                    resolved_chrom_col = candidate
                    break

        from collections.abc import Mapping

        if ploidy is not None:
            if isinstance(ploidy, str):
                if ploidy not in self.sample_metadata.columns:
                    raise ValueError(
                        f"ploidy={ploidy!r} not found in sample_metadata; "
                        f"available columns: {list(self.sample_metadata.columns)}."
                    )
                ploidy_series = self.sample_metadata[ploidy].reindex(self.columns)
            elif isinstance(ploidy, (pd.Series, Mapping)):
                ploidy_input = (
                    ploidy if isinstance(ploidy, pd.Series) else pd.Series(ploidy)
                )
                missing = pd.Index(self.columns).difference(ploidy_input.index)
                if not missing.empty:
                    raise ValueError(
                        f"ploidy is missing for sample(s): {missing.tolist()}."
                    )
                ploidy_series = ploidy_input.reindex(self.columns)
            else:
                raise TypeError(
                    "ploidy must be a sample_metadata column name, Series, or mapping."
                )
            ploidy_numeric = pd.to_numeric(ploidy_series, errors="coerce")
            invalid = (
                ploidy_numeric.isna()
                | ~np.isfinite(ploidy_numeric)
                | (ploidy_numeric <= 0)
            )
            if invalid.any():
                bad = ploidy_numeric.index[invalid].tolist()
                raise ValueError(
                    f"ploidy must be positive finite numbers for every sample; "
                    f"invalid sample(s): {bad}."
                )
            autosomal_neutral = np.maximum(1, np.floor(ploidy_numeric + 0.5)).astype(
                int
            )
            haploid_neutral = np.maximum(
                1, np.floor(ploidy_numeric / 2.0 + 0.5)
            ).astype(int)
        else:
            autosomal_neutral = pd.Series(2, index=self.columns, dtype=int)
            haploid_neutral = pd.Series(1, index=self.columns, dtype=int)
            if "ploidy" in self.sample_metadata.columns:
                meta_ploidy = pd.to_numeric(
                    self.sample_metadata["ploidy"].reindex(self.columns),
                    errors="coerce",
                )
                if (
                    meta_ploidy.notna().any()
                    and (np.floor(meta_ploidy.dropna() + 0.5) != 2).any()
                ):
                    warnings.warn(
                        "to_binary_table() assumes a diploid autosomal baseline (CN=2), "
                        "but sample_metadata['ploidy'] contains non-diploid samples. "
                        "Pass ploidy='ploidy' to adjust neutral baselines per sample.",
                        UserWarning,
                        stacklevel=3,
                    )
            else:
                numeric_df = pd.DataFrame(self).apply(pd.to_numeric, errors="coerce")
                medians = numeric_df.median(axis=0, skipna=True)
                high_ploidy_samples = medians[medians >= 3].index.tolist()
                if high_ploidy_samples:
                    warnings.warn(
                        "to_binary_table() assumes a diploid autosomal baseline (CN=2), "
                        f"but sample(s) {high_ploidy_samples[:5]} have median copy number >= 3 "
                        "(possible whole-genome doubling). Pass ploidy=... to use "
                        "per-sample ploidy baselines.",
                        UserWarning,
                        stacklevel=3,
                    )

        baseline = pd.DataFrame(
            np.tile(autosomal_neutral.to_numpy(dtype=int), (len(self.index), 1)),
            index=self.index,
            columns=self.columns,
            dtype=int,
        )

        if sex is not None:
            if resolved_chrom_col is None:
                raise ValueError(
                    "sex-aware absolute_cn binarization requires chromosome metadata "
                    "in feature_metadata (e.g. feature_metadata['chromosome']) or "
                    "an explicit chrom_col=..., available columns: "
                    f"{list(self.feature_metadata.columns)}."
                )
            if isinstance(sex, str):
                if sex not in self.sample_metadata.columns:
                    raise ValueError(
                        f"sex={sex!r} not found in sample_metadata; "
                        f"available columns: {list(self.sample_metadata.columns)}."
                    )
                sex_series = self.sample_metadata[sex].reindex(self.columns)
            elif isinstance(sex, (pd.Series, Mapping)):
                sex_input = sex if isinstance(sex, pd.Series) else pd.Series(sex)
                missing = pd.Index(self.columns).difference(sex_input.index)
                if not missing.empty:
                    raise ValueError(
                        f"sex is missing for sample(s): {missing.tolist()}."
                    )
                sex_series = sex_input.reindex(self.columns)
            else:
                raise TypeError(
                    "sex must be a sample_metadata column name, Series, or mapping."
                )

            normalized_sex = {}
            for sample_id, raw_value in sex_series.items():
                if pd.isna(raw_value):
                    raise ValueError(
                        f"sex value for sample {sample_id!r} is missing; expected "
                        "'male'/'M'/'XY' or 'female'/'F'/'XX'."
                    )
                token = str(raw_value).strip().lower()
                if token in {"m", "male", "xy"}:
                    normalized_sex[sample_id] = "male"
                elif token in {"f", "female", "xx"}:
                    normalized_sex[sample_id] = "female"
                else:
                    raise ValueError(
                        f"Unrecognized sex value {raw_value!r} for sample {sample_id!r}; "
                        "expected 'male'/'M'/'XY' or 'female'/'F'/'XX'."
                    )

            chrom_norm = (
                self.feature_metadata[resolved_chrom_col]
                .reindex(self.index)
                .astype(str)
                .str.strip()
                .str.lower()
                .str.removeprefix("chr")
            )
            is_x = chrom_norm.eq("x")
            is_y = chrom_norm.eq("y")
            male_cols = [s for s, v in normalized_sex.items() if v == "male"]
            female_cols = [s for s, v in normalized_sex.items() if v == "female"]
            if male_cols:
                if is_x.any():
                    baseline.loc[is_x, male_cols] = haploid_neutral.loc[
                        male_cols
                    ].to_numpy(dtype=int)
                if is_y.any():
                    baseline.loc[is_y, male_cols] = haploid_neutral.loc[
                        male_cols
                    ].to_numpy(dtype=int)
            if female_cols and is_y.any():
                baseline.loc[is_y, female_cols] = 0
        elif resolved_chrom_col is not None:
            chrom_norm = (
                self.feature_metadata[resolved_chrom_col]
                .reindex(self.index)
                .astype(str)
                .str.strip()
                .str.lower()
                .str.removeprefix("chr")
            )
            if chrom_norm.isin({"x", "y"}).any():
                hint = (
                    "Pass sex='sex' "
                    if "sex" in self.sample_metadata.columns
                    else "Pass sex=... "
                )
                warnings.warn(
                    "to_binary_table() assumes a diploid autosomal baseline (CN=2) "
                    "for chrX/chrY features, which marks normal male hemizygous "
                    f"calls (CN=1) as events. {hint}to apply sex-chromosome baselines.",
                    UserWarning,
                    stacklevel=3,
                )

        return baseline

    @classmethod
    def from_pivot_table(
        cls,
        table: PivotTable,
        value_scale: str | None = None,
    ) -> "CopyNumberVariationTable":
        """
        Create a CopyNumberVariationTable object from a PivotTable object, preserving all metadata.

        Parameters
        ----------
        table : PivotTable
            A PivotTable object containing sample_metadata and feature_metadata attributes.
        value_scale : str, optional
            Explicit value scale (``'gistic_discrete'``, ``'absolute_cn'``,
            ``'log2_ratio'``). Defaults to ``table.value_scale`` when ``table``
            is already a ``CopyNumberVariationTable``, otherwise ``None``.

        Returns
        -------
        CopyNumberVariationTable
            A CopyNumberVariationTable object with original sample_metadata and feature_metadata preserved.
        """
        if not hasattr(table, "sample_metadata") or not hasattr(
            table, "feature_metadata"
        ):
            raise ValueError(
                "PivotTable must have sample_metadata and feature_metadata attributes."
            )

        resolved_scale = (
            value_scale
            if value_scale is not None
            else (
                table.value_scale
                if isinstance(table, CopyNumberVariationTable)
                else None
            )
        )
        cnv_table = cls(
            table.values,
            index=table.index,
            columns=table.columns,
            value_scale=resolved_scale,
        )
        cnv_table.sample_metadata = table.sample_metadata.copy()
        cnv_table.feature_metadata = table.feature_metadata.copy()
        cnv_table.observation_mask = (
            None if table.observation_mask is None else table.observation_mask.copy()
        )
        cnv_table.sample_manifest = (
            None if table.sample_manifest is None else table.sample_manifest.copy()
        )
        cnv_table._validate_metadata()
        return cnv_table

    @classmethod
    def read_gistic_arm_level(
        cls,
        file_path: str,
    ):
        """
        Read GISTIC broad data by arm level file.

        Parameters
        ----------
        file_path : str
            Path to the GISTIC arm-level results file.

        Returns
        -------
        CopyNumberVariationTable
            Arm-level copy number data with one row per arm present in the
            file (including X/Y), in genomic order 1p..22q, Xp..Yq. Arms the
            file does not report (e.g. acrocentric p-arms) are not added.
        """
        df = pd.read_csv(file_path, sep="\t", index_col=0)
        df.columns = df.columns.str.replace(".call", "", regex=False)
        df = df.fillna(0)
        canonical = [
            arm for c in (*range(1, 23), "X", "Y") for arm in (f"{c}p", f"{c}q")
        ]
        order = [arm for arm in canonical if arm in df.index] + [
            arm for arm in df.index if arm not in canonical
        ]
        table = CopyNumberVariationTable(df, value_scale="log2_ratio").reindex(
            index=order
        )
        table.feature_metadata["Chromosome"] = table.index.str.replace(
            "p", ""
        ).str.replace("q", "")
        table.feature_metadata["Arm"] = table.feature_metadata.index.str[-1]
        return table.rename_index_and_columns()

    @classmethod
    def read_gistic_gene_level(
        cls,
        file_path: str,
        feature_columns: list[str] | None = None,
        samples: list[str] | None = None,
    ):
        """
        Read GISTIC results file and create a CopyNumberVariationTable object.

        This method reads GISTIC output files (typically all_data_by_genes.txt or
        all_thresholded.by_genes.txt) and converts them into a CopyNumberVariationTable object with
        properly formatted feature and sample metadata.

        Parameters
        ----------
        file_path : str
            Path to the GISTIC results file (tab-separated format).
        feature_columns : list of str, default ["Gene Symbol", "Gene ID", "Cytoband"]
            List of column names to be treated as feature metadata. These columns
            will be separated from the main data matrix.
        samples : None or list of str, optional
            List of sample names to subset. If None, all samples are kept.
            Only samples present in both the data and this list will be retained.

        Returns
        -------
        CopyNumberVariationTable
            A CopyNumberVariationTable object containing:
            - Main data matrix with gene symbols as index
            - feature_metadata with gene information and parsed chromosome data
            - sample_metadata with case_ID and sample_type extracted from column names

        Raises
        ------
        ValueError
            If 'Gene Symbol' column is not found in the input file.

        Notes
        -----
        The method performs several data processing steps:
        1. Removes '.call' suffix from column names
        2. Separates feature metadata from data columns
        3. Parses sample names to extract case_ID and sample_type (split by last '_')
        4. Parses Cytoband information into Chromosome, Arm, and Band columns
        5. Subsets data to specified samples if provided

        The Cytoband parsing supports both numeric chromosomes (1-22) and
        sex chromosomes (X, Y) using the pattern: chromosome + arm (p/q) + band,
        with or without a ``chr`` prefix. Labels that cannot be parsed get
        missing Chromosome/Arm/Band values and a warning.

        Examples
        --------
        >>> cnv = CopyNumberVariationTable.read_gistic_gene_level('data/all_data_by_genes.txt')
        >>> cnv = CopyNumberVariationTable.read_gistic_gene_level('data/all_thresholded.by_genes.txt',
        ...                       feature_columns=['Gene Symbol', 'Gene ID', 'Cytoband', 'Locus ID'])
        >>> cnv = CopyNumberVariationTable.read_gistic_gene_level('data/all_data_by_genes.txt',
        ...                       samples=['LUAD_001_T', 'LUAD_002_T'])
        """

        if feature_columns is None:
            feature_columns = ["Gene Symbol", "Gene ID", "Cytoband"]

        df = pd.read_csv(file_path, sep="\t")
        if "Gene Symbol" not in df.columns:
            raise ValueError("Gene Symbol column is required.")

        df = df.copy()  # Avoid modifying the original DataFrame
        df = df.set_index("Gene Symbol")
        df.columns = df.columns.str.replace(".call", "", regex=False)

        # Separate feature columns from data columns
        feature_mask = df.columns.isin(feature_columns)
        data_columns = df.loc[:, ~feature_mask]
        metadata_columns = df.loc[:, feature_mask]

        # Create CopyNumberVariationTable object (inherits from PivotTable)
        table = cls(data_columns)
        table.feature_metadata = metadata_columns.copy()

        # Process sample metadata - extract case_ID and sample_type from column names
        # "LUAD_001_T" -> ("LUAD_001", "T"). IDs without "_" (e.g. TCGA
        # barcodes) used to crash here; keep the whole ID as case_ID.
        parts = [
            name.rsplit("_", 1) if "_" in name else [name, pd.NA]
            for name in table.columns.astype(str)
        ]
        table.sample_metadata["case_ID"] = [case_id for case_id, _ in parts]
        table.sample_metadata["sample_type"] = [sample_type for _, sample_type in parts]

        # Process chromosome information - parse cytoband into components
        if "Cytoband" in table.feature_metadata.columns:
            table._set_cytoband_columns(table.feature_metadata["Cytoband"])

        # Subset samples if specified
        if samples is not None:
            available_samples = table.columns[table.columns.isin(samples)].tolist()
            if available_samples:
                table = table.subset(samples=available_samples)
            else:
                warnings.warn(
                    f"No matching samples found from {len(samples)} specified samples",
                    UserWarning,
                    stacklevel=2,
                )

        return table.rename_index_and_columns()

    def annotate_cytobands(
        self, cytoband_col: str | None = None
    ) -> "CopyNumberVariationTable":
        """
        Add ``Chromosome``, ``Arm`` and ``Band`` parsed from full cytobands.

        ``9p21.3``, ``chr9p21.3`` and ``chrXq28`` are all accepted. The result
        works with :meth:`sort_by_chromosome` and ``.plot.band_ratio()``.

        Parameters
        ----------
        cytoband_col : str, optional
            ``feature_metadata`` column holding the cytobands. By default the
            column named ``cytoband`` (any letter case) is used.

        Returns
        -------
        CopyNumberVariationTable
            A copy with the annotation columns added (existing ones with the
            same names are replaced). Features whose cytoband cannot be parsed
            get missing values and a warning.

        Raises
        ------
        ValueError
            If the column is missing or none of its values is a full cytoband.

        Examples
        --------
        >>> cnv.feature_metadata["cytoband"] = ["chr9p21.3", "1q21.3"]
        >>> cnv = cnv.annotate_cytobands()
        >>> cnv.feature_metadata["Chromosome"].tolist()
        ['9', '1']
        """
        available = list(self.feature_metadata.columns)
        if cytoband_col is None:
            cytoband_col = self._feature_column("Cytoband")
            if cytoband_col is None:
                raise ValueError(
                    "No 'cytoband' column in feature_metadata; pass "
                    f"cytoband_col=... (available columns: {available})."
                )
        elif cytoband_col not in available:
            raise ValueError(
                f"cytoband_col={cytoband_col!r} not found in feature_metadata; "
                f"available columns: {available}."
            )

        cytobands = self.feature_metadata[cytoband_col]
        if _parse_cytobands(cytobands)["Chromosome"].isna().all():
            raise ValueError(
                f"No value in feature_metadata[{cytoband_col!r}] is a full "
                "cytoband such as '9p21.3' or 'chr9p21.3'; got e.g. "
                f"{cytobands.head(3).tolist()}."
            )
        table = self.copy()
        table._set_cytoband_columns(cytobands)
        return table

    def _set_cytoband_columns(self, cytobands: pd.Series) -> None:
        """Write parsed, sortable cytoband columns in place; warn on bad labels."""
        parsed = _parse_cytobands(cytobands)
        unparsed = cytobands[parsed["Chromosome"].isna() & cytobands.notna()]
        if len(unparsed):
            warnings.warn(
                f"{len(unparsed)} of {len(cytobands)} cytobands could not be "
                f"parsed, e.g. {unparsed.unique()[:3].tolist()}; expected labels "
                "such as '9p21.3' or 'chr9p21.3'. Their Chromosome/Arm/Band are "
                "missing.",
                UserWarning,
                stacklevel=3,
            )
        for column in ("Chromosome", "Arm", "Band"):
            self.feature_metadata[column] = parsed[column].to_numpy()
        self._prepare_chromosomal_sorting()

    def _feature_column(self, name: str) -> str | None:
        """Find a ``feature_metadata`` column by name, ignoring letter case."""
        columns = list(self.feature_metadata.columns)
        if name in columns:
            return name
        return next((c for c in columns if str(c).lower() == name.lower()), None)

    def _cytoband_loci(self) -> pd.Series | None:
        """Full locus (``9p21.3``) per feature, as a genomically ordered categorical.

        Uses the first source that yields a locus: a cytoband column, separate
        Chromosome/Arm/Band columns, a ``Band`` column that already holds full
        loci, then the feature index. A bare ``Band`` such as ``21.3`` exists on
        many chromosomes and is never used alone. Returns ``None`` if no source
        works.
        """
        metadata = self.feature_metadata
        cytoband, chromosome, arm, band = (
            self._feature_column(name)
            for name in ("Cytoband", "Chromosome", "Arm", "Band")
        )
        sources = []
        if cytoband is not None:
            sources.append(metadata[cytoband])
        if None not in (chromosome, arm, band):
            sources.append(
                _normalize_chromosomes(metadata[chromosome]).astype("string")
                + metadata[arm].astype("string")
                + metadata[band].astype("string").str.replace(r"\.0$", "", regex=True)
            )
        if band is not None:
            sources.append(metadata[band])
        sources.append(pd.Series(self.index, index=self.index))

        for source in sources:
            parsed = _parse_cytobands(source)
            if parsed["Chromosome"].notna().any():
                break
        else:
            return None

        parsed["locus"] = parsed["Chromosome"] + parsed["Arm"] + parsed["Band"]
        ordered_loci = (
            parsed.dropna(subset=["locus"])
            .drop_duplicates("locus")
            .assign(
                chromosome_rank=lambda df: df["Chromosome"].map(
                    _CHROMOSOME_ORDER.index
                ),
                band_number=lambda df: df["Band"].astype(float),
            )
            .sort_values(["chromosome_rank", "Arm", "band_number"])["locus"]
        )
        return pd.Series(
            pd.Categorical(parsed["locus"], categories=ordered_loci, ordered=True),
            index=self.index,
            name="Cytoband",
        )

    def _prepare_chromosomal_sorting(self) -> None:
        """
        Prepare chromosome, arm, and band columns for proper sorting.

        Converts chromosome, arm, and band columns to categorical data types
        with proper ordering for genomic position sorting.

        Notes
        -----
        This method modifies the feature_metadata in place by:
        1. Converting Chromosome to categorical with order: 1, 2, ..., 22, X, Y
        2. Converting Arm to categorical with order: p, q
        3. Adding a Band_numeric column for numerical sorting of bands
        """
        if not all(
            col in self.feature_metadata.columns
            for col in ["Chromosome", "Arm", "Band"]
        ):
            return

        # Convert chromosome to categorical for proper sorting
        # Define the order: 1, 2, ..., 22, X, Y
        self.feature_metadata["Chromosome"] = pd.Categorical(
            _normalize_chromosomes(self.feature_metadata["Chromosome"]),
            categories=_CHROMOSOME_ORDER,
            ordered=True,
        )

        # Convert arm to categorical (p comes before q)
        self.feature_metadata["Arm"] = pd.Categorical(
            self.feature_metadata["Arm"], categories=_ARM_ORDER, ordered=True
        )

        # Convert band to numeric for proper sorting
        self.feature_metadata["Band_numeric"] = pd.to_numeric(
            self.feature_metadata["Band"], errors="coerce"
        )

    def sort_by_chromosome(self, ascending: bool = True) -> "CopyNumberVariationTable":
        """
        Sort CopyNumberVariationTable data by chromosomal position.

        Sorts the CopyNumberVariationTable data by chromosome number, arm (p/q), and band position.
        Handles both numeric chromosomes (1-22) and sex chromosomes (X, Y).

        Parameters
        ----------
        ascending : bool, default True
            Whether to sort in ascending order. If False, sorts in descending order.

        Returns
        -------
        CopyNumberVariationTable
            A new CopyNumberVariationTable object with features sorted by chromosomal position.

        Notes
        -----
        The sorting order is:
        1. Chromosome: 1, 2, ..., 22, X, Y
        2. Arm: p (short arm) before q (long arm)
        3. Band: numerical order (e.g., 11.1, 11.2, 12.1)

        Requires the feature_metadata to have 'Chromosome', 'Arm', and 'Band' columns,
        which are typically created by the read_gistic method when parsing Cytoband information.

        Examples
        --------
        >>> cnv_sorted = cnv_table.sort_by_chromosome()
        >>> cnv_desc = cnv_table.sort_by_chromosome(ascending=False)
        """
        if not all(
            col in self.feature_metadata.columns
            for col in ["Chromosome", "Arm", "Band"]
        ):
            raise ValueError(
                "Chromosome, Arm, and Band columns are required for sorting. "
                "These are typically created by parsing Cytoband information."
            )

        # Create a copy to avoid modifying the original object
        sorted_cnv_table = self.copy()

        # Prepare chromosomal data for sorting if not already done
        if "Band_numeric" not in sorted_cnv_table.feature_metadata.columns:
            sorted_cnv_table._prepare_chromosomal_sorting()

        # Sort by chromosome, arm, and band
        sort_columns = ["Chromosome", "Arm", "Band_numeric"]
        sort_order = [ascending] * len(sort_columns)

        sorted_indices = sorted_cnv_table.feature_metadata.sort_values(
            sort_columns, ascending=sort_order
        ).index

        # Reorder the CopyNumberVariationTable data and metadata
        sorted_cnv_table = sorted_cnv_table.subset(features=sorted_indices)

        # Clean up temporary column
        sorted_cnv_table.feature_metadata.drop("Band_numeric", axis=1, inplace=True)

        return sorted_cnv_table

    def to_thresholded_cnv(self) -> CopyNumberVariationTable:
        """
        Convert continuous CNV values to discrete thresholded categories.

        Each value is mapped to one of five integer levels based on
        per-sample thresholds stored in ``sample_metadata``:
        -2 (deep deletion), -1 (shallow deletion), 0 (neutral),
        +1 (low-level gain), +2 (high-level amplification).

        Returns
        -------
        CopyNumberVariationTable
            A new table with the same shape where every cell contains
            an integer in {-2, -1, 0, 1, 2}.

        Raises
        ------
        KeyError
            If ``sample_metadata`` does not contain the required threshold
            columns: ``del_high_threshold``, ``del_low_threshold``,
            ``amp_low_threshold``, ``amp_high_threshold``.
        """
        cutoffs = self.sample_metadata.loc[
            :,
            [
                "del_high_threshold",
                "del_low_threshold",
                "amp_low_threshold",
                "amp_high_threshold",
            ],
        ]

        def classify_cnv_column(column, cutoffs):
            sample = column.name
            thresholds = cutoffs.loc[sample]
            return column.apply(
                lambda x: (
                    -2
                    if x < thresholds["del_high_threshold"]
                    else -1
                    if x < thresholds["del_low_threshold"]
                    else +2
                    if x > thresholds["amp_high_threshold"]
                    else +1
                    if x > thresholds["amp_low_threshold"]
                    else 0
                )
            )

        thresholded_cnv = self.apply(
            lambda col: classify_cnv_column(col, cutoffs), axis=0
        )
        thresholded_cnv.value_scale = "gistic_discrete"
        return thresholded_cnv

    @staticmethod
    def read_all_gistic(
        all_data_by_genes_file,
        sample_cutoffs_file,
        all_thresholded_by_genes_file,
        broad_values_by_arm_file,
    ):
        """
        Read all GISTIC output files and create CopyNumberVariationTable objects.

        Parameters
        ----------
        all_data_by_genes_file : str
            Path to the GISTIC all_data_by_genes.txt file.
        sample_cutoffs_file : str
            Path to the GISTIC sample_cutoffs.txt file.
        all_thresholded_by_genes_file : str
            Path to the GISTIC all_thresholded.by_genes.txt file.
        broad_values_by_arm_file : str
            Path to the GISTIC broad_values_by_arm.txt file.

        Returns
        -------
        tuple
            A tuple containing:
            - all_data_by_genes_table : CopyNumberVariationTable
            - sample_cutoff_df : pd.DataFrame
            - thresholded_cnv_table : CopyNumberVariationTable
            - broad_values_by_arm_table : CopyNumberVariationTable
        """

        all_data_by_genes_table = CopyNumberVariationTable.read_gistic_gene_level(
            all_data_by_genes_file
        )
        all_data_by_genes_table.value_scale = "log2_ratio"
        sample_cutoff_df = read_sample_cutoff_file(sample_cutoffs_file)
        thresholded_cnv_table = CopyNumberVariationTable.read_gistic_gene_level(
            all_thresholded_by_genes_file,
            feature_columns=["Gene Symbol", "Gene ID", "Cytoband", "Locus ID"],
        )
        thresholded_cnv_table.value_scale = "gistic_discrete"
        broad_values_by_arm_table = CopyNumberVariationTable.read_gistic_arm_level(
            broad_values_by_arm_file
        )

        # Add sample metadata to the tables
        all_data_by_genes_table = all_data_by_genes_table.add_sample_metadata(
            sample_cutoff_df, fill_value=np.nan
        )
        thresholded_cnv_table = thresholded_cnv_table.add_sample_metadata(
            sample_cutoff_df, fill_value=np.nan
        )
        return (
            all_data_by_genes_table,
            sample_cutoff_df,
            thresholded_cnv_table,
            broad_values_by_arm_table,
        )

    def to_cluster_table(
        self, cluster_col: str = "cluster"
    ) -> CopyNumberVariationTable:
        """
        Aggregate features by cluster label and return a cluster-level table.

        Groups features (rows) according to ``cluster_col`` in
        ``feature_metadata`` and computes the mean CNV value per cluster
        per sample.

        Parameters
        ----------
        cluster_col : str, default "cluster"
            Name of the column in ``feature_metadata`` that contains cluster
            assignments.

        Returns
        -------
        CopyNumberVariationTable
            A new table whose rows are clusters and whose columns are samples.
            The ``feature_metadata`` of the returned table contains:
            ``unique_chr_arm``, ``features`` (list of original feature names),
            and ``features_count``.

        Raises
        ------
        ValueError
            If ``cluster_col`` is not found in ``feature_metadata``.
        """
        if cluster_col not in self.feature_metadata.columns:
            raise ValueError(f"Column '{cluster_col}' not found in feature_metadata.")
        # save clustering results
        table = self.copy()
        table.feature_metadata["chr_arm"] = (
            table.feature_metadata["Chromosome"].astype(str)
            + table.feature_metadata["Arm"]
        )
        table[cluster_col] = table.feature_metadata[cluster_col]

        # to cluster table
        cluster_table = CopyNumberVariationTable(
            pd.DataFrame(table).groupby(cluster_col).mean()
        )
        cluster_table.sample_metadata = table.sample_metadata

        gb = table.feature_metadata.groupby(cluster_col)
        cluster_table.feature_metadata["unique_chr_arm"] = gb["chr_arm"].unique()
        cluster_table.feature_metadata["features"] = gb.apply(lambda df: list(df.index))
        cluster_table.feature_metadata["features_count"] = (
            cluster_table.feature_metadata["features"].apply(len)
        )
        return cluster_table.rename_index_and_columns()

    def plot_cnv_band_ratio(self, *args, **kwargs) -> pd.DataFrame:
        """Deprecated alias for ``.plot.band_ratio()``."""
        warn_deprecated(
            "CopyNumberVariationTable.plot_cnv_band_ratio()",
            "CopyNumberVariationTable.plot.band_ratio()",
        )
        return self.plot.band_ratio(*args, **kwargs)

    def _cnv_band_ratio(
        self,
        cluster_id: str | None = None,
        modes: tuple[str, ...] = ("gain", "loss"),
        threshold: float = 0.1,
        sample_type: str | None = None,
        subtype_order: list[str] | None = None,
        group_col: str = "subtype",
    ) -> tuple[dict[str, pd.DataFrame], pd.Series]:
        """
        Compute the statistics drawn by ``.plot.band_ratio()``.

        Features are averaged per full locus (``9p21.3``) and sample; a sample
        is altered when that mean exceeds ``threshold`` (gain) or falls below
        ``-threshold`` (loss). Samples without any observed value in a band are
        left out of that band's denominator. See
        :meth:`CopyNumberVariationTablePlot.band_ratio` for the parameters.

        Returns
        -------
        tuple[dict[str, pd.DataFrame], pd.Series]
            One cytoband x group frequency table per mode, and the number of
            samples per group.
        """
        if not threshold >= 0:
            raise ValueError(
                f"threshold must be >= 0, got {threshold!r}; losses are already "
                "compared against -threshold."
            )
        self._require_diploid_centred_values()

        # Report every missing prerequisite at once.
        problems = []
        feature_columns = list(self.feature_metadata.columns)
        sample_columns = list(self.sample_metadata.columns)
        if cluster_id is not None and "cluster" not in feature_columns:
            problems.append(
                f"cluster_id={cluster_id!r} needs a 'cluster' column in "
                "feature_metadata; omit cluster_id to use all features"
            )
        loci = self._cytoband_loci()
        if loci is None:
            problems.append(
                "full cytobands such as '9p21.3' are needed in feature_metadata: "
                "a 'cytoband' column, or 'Chromosome' + 'Arm' + 'Band' (a bare "
                f"Band is ambiguous); available columns: {feature_columns}"
            )
        if group_col not in sample_columns:
            problems.append(
                f"group_col={group_col!r} not found in sample_metadata; "
                f"available columns: {sample_columns}"
            )
        if problems:
            raise ValueError(
                "band_ratio() is missing prerequisites:\n- " + "\n- ".join(problems)
            )

        # Select features and samples.
        features = pd.Series(True, index=self.index)
        if cluster_id is not None:
            features = self.feature_metadata["cluster"] == cluster_id
            if not features.any():
                raise ValueError(
                    f"No features found for cluster {cluster_id!r}; available: "
                    f"{self.feature_metadata['cluster'].dropna().unique().tolist()}."
                )
        n_without_locus = int((features & loci.isna()).sum())
        if n_without_locus:
            warnings.warn(
                f"band_ratio() leaves out {n_without_locus} of "
                f"{int(features.sum())} features without a parseable cytoband.",
                UserWarning,
                stacklevel=3,
            )
            features &= loci.notna()
            if not features.any():
                raise ValueError("No selected feature has a parseable cytoband.")

        samples = self._band_ratio_samples(sample_type)
        groups = self.sample_metadata[group_col]
        n_without_group = int((samples & groups.isna()).sum())
        if n_without_group:
            warnings.warn(
                f"band_ratio() leaves out {n_without_group} samples without a "
                f"{group_col!r} value.",
                UserWarning,
                stacklevel=3,
            )
            samples &= groups.notna()
        if subtype_order is not None:
            samples &= groups.isin(subtype_order)
        if not samples.any():
            raise ValueError(
                f"No samples left to plot; {group_col!r} values are "
                f"{groups.dropna().unique().tolist()}, "
                f"subtype_order={subtype_order!r}."
            )
        groups = groups[samples]

        # Mean per band and sample; NaN marks bands without any observed value.
        values = pd.DataFrame(self)
        if self.observation_mask is not None:
            values = values.where(self.observation_mask.to_frame())
        band_means = (
            values.loc[features, samples].groupby(loci[features], observed=True).mean()
        )
        band_means.index = pd.Index(band_means.index.astype(str), name="Cytoband")
        evaluable = band_means.notna()
        n_incomplete = int((~evaluable).any(axis=0).sum())
        if n_incomplete:
            warnings.warn(
                f"{n_incomplete} of {evaluable.shape[1]} samples have no data in "
                "at least one cytoband; they are excluded from the denominator of "
                "those cytobands.",
                UserWarning,
                stacklevel=3,
            )

        group_sizes = groups.groupby(groups, observed=True).size()
        if subtype_order is not None:
            group_sizes = group_sizes.loc[
                [group for group in subtype_order if group in group_sizes.index]
            ]
        frequencies = {}
        for mode in modes:
            altered = (
                band_means > threshold if mode == "gain" else band_means < -threshold
            )
            frequencies[mode] = pd.DataFrame(
                {
                    group: altered.loc[:, groups == group].sum(axis=1)
                    / evaluable.loc[:, groups == group].sum(axis=1)
                    for group in group_sizes.index
                }
            ).rename_axis(columns=group_col)
        return frequencies, group_sizes

    def _band_ratio_samples(self, sample_type: str | None) -> pd.Series:
        """Boolean sample selection for ``band_ratio(sample_type=...)``."""
        everything = pd.Series(True, index=self.columns)
        if "sample_type" not in self.sample_metadata.columns:
            if sample_type is not None:
                warnings.warn(
                    f"sample_type={sample_type!r} is ignored because sample_metadata "
                    "has no 'sample_type' column; all samples are used.",
                    UserWarning,
                    stacklevel=4,
                )
            return everything

        sample_types = self.sample_metadata["sample_type"]
        available = sample_types.dropna().unique().tolist()
        if sample_type is None:
            if "T" not in available:
                if len(available) > 1:
                    warnings.warn(
                        f"band_ratio() pools sample types {available}; pass "
                        "sample_type=... to select one.",
                        UserWarning,
                        stacklevel=4,
                    )
                return everything
            sample_type = "T"
        selected = (sample_types == sample_type).fillna(False).astype(bool)
        if not selected.any():
            raise ValueError(
                f"No samples found for sample_type {sample_type!r}; "
                f"available: {available}."
            )
        return selected

    def _require_diploid_centred_values(self) -> None:
        """Reject absolute copy numbers, whose neutral value is 2 rather than 0."""
        conversion = (
            "Convert to log2 ratios first, e.g. `log2 = np.log2((table + 0.01) / 2); "
            "log2.value_scale = 'log2_ratio'` (use each sample's ploidy instead of 2 "
            "for non-diploid tumors)."
        )
        if self.value_scale == "absolute_cn":
            raise ValueError(
                "band_ratio() compares values with +/-threshold around 0, but this "
                "table has value_scale='absolute_cn' where diploid is 2, so every "
                f"normal sample would count as a gain. {conversion}"
            )
        if self.value_scale is None:
            values = pd.DataFrame(self).to_numpy(dtype=float)
            values = values[~np.isnan(values)]
            if values.size and values.min() >= 0 and np.median(values) >= 1.5:
                warnings.warn(
                    "value_scale is not set and the values look like absolute copy "
                    "numbers (no negatives, median >= 1.5); band_ratio() expects "
                    f"values centred on 0. {conversion}",
                    UserWarning,
                    stacklevel=4,
                )

    @staticmethod
    def to_cnv_table(all_sample_df: pd.DataFrame) -> CopyNumberVariationTable:
        """
        Build a CopyNumberVariationTable from a long-format DataFrame.

        Pivots ``all_sample_df`` so that genes become rows and samples become
        columns, then attaches gene-level metadata (name, chromosome, start,
        end).  Duplicate gene names are disambiguated by appending the
        Ensembl gene ID.

        Parameters
        ----------
        all_sample_df : pd.DataFrame
            Long-format DataFrame with at least the columns ``gene_id``,
            ``gene_name``, ``chromosome``, ``start``, ``end``,
            ``sample_ID``, and ``copy_number``.

        Returns
        -------
        CopyNumberVariationTable
            A table indexed by (unique) gene name with samples as columns.
        """
        cnv_matrix = all_sample_df.pivot_table(
            index="gene_id",  # ENSG ID to avoid duplication
            columns="sample_ID",
            values="copy_number",
        )

        feature_metadata = all_sample_df.drop_duplicates(subset=["gene_id"]).set_index(
            "gene_id"
        )[["gene_name", "chromosome", "start", "end"]]

        # create CopyNumberVariationTable object
        table = CopyNumberVariationTable(cnv_matrix, value_scale="absolute_cn")
        table = table.add_feature_metadata(feature_metadata, fill_value=np.nan)
        table._validate_metadata()

        # make gene_name unique
        dup_genes = table.feature_metadata.gene_name[
            table.feature_metadata.gene_name.duplicated()
        ].unique()
        dup_mask = table.feature_metadata.gene_name.isin(
            dup_genes
        )  # if gene_name is duplicated
        table.feature_metadata.loc[dup_mask, "gene_name"] = (
            table.feature_metadata.gene_name[dup_mask]
            + "|"
            + table.feature_metadata.index[dup_mask]
        )  # add ENSG ID to duplicated gene_name

        # set index to gene_name
        table.index = table.feature_metadata.gene_name
        table.feature_metadata.index = table.feature_metadata.gene_name
        return table


def read_sample_cutoff_file(sample_cutoff_file: str) -> pd.DataFrame:
    """
    Read the sample cutoff file and extract the amp_thresh and del_thresh values.

    Parameters
    ----------
    sample_cutoff_file : str
        Path to the sample cutoff file.

    Returns
    -------
    pd.DataFrame
        DataFrame containing sample cutoff data with amp_threshold and del_threshold columns.
    """
    with open(sample_cutoff_file, "r") as f:
        first_line = f.readline().strip()

    match = re.search(r"amp_thresh=([\d.]+), del_thresh=([\d.]+)", first_line)
    if not match:
        raise ValueError(
            "Could not find amp_thresh and del_thresh in the first line of the file."
        )

    amp_threshold = float(match.group(1))
    del_threshold = float(match.group(2))
    sample_cutoffs_df = pd.read_csv(
        sample_cutoff_file, sep="\t", skiprows=1, index_col=0
    )  # pass header
    sample_cutoffs_df.index = sample_cutoffs_df.index.str.replace(".call", "")
    sample_cutoffs_df = sample_cutoffs_df.rename(
        columns={"High": "amp_high_threshold", "Low": "del_high_threshold"}
    )
    sample_cutoffs_df["amp_low_threshold"] = amp_threshold
    sample_cutoffs_df["del_low_threshold"] = -del_threshold
    column_order = [
        "del_high_threshold",
        "del_low_threshold",
        "amp_low_threshold",
        "amp_high_threshold",
    ]
    sample_cutoffs_df = sample_cutoffs_df.reindex(columns=column_order)
    return sample_cutoffs_df


def tcga_sample_type(TCGA_barcode: str) -> str:
    """
    Determine the sample type from a TCGA barcode suffix.

    Parses the two-digit sample-type code near the end of the barcode
    and returns a single-character label.

    Parameters
    ----------
    TCGA_barcode : str
        A TCGA-style barcode ending with a sample-type portion
        (e.g., ``"TCGA-XX-XXXX-01A"``).

    Returns
    -------
    str
        ``"T"`` for tumor (codes 00-09), ``"N"`` for normal (codes 10-19),
        or ``"C"`` for control (codes 20-29).

    Raises
    ------
    ValueError
        If the barcode does not match the expected format or the
        sample-type code is 30 or above.
    """
    pattern = r"-([0-2][0-9])[A-Z]$"
    match = re.search(pattern, TCGA_barcode)
    if not match:
        raise ValueError(f"Barcode {TCGA_barcode} does not match expected format.")
    sample_type = int(match.group(1))
    if sample_type < 10:
        return "T"  # Tumor
    elif sample_type < 20:
        return "N"  # Normal
    elif sample_type < 30:
        return "C"  # Control
    else:
        raise ValueError(f"Sample type code {sample_type} is not recognized.")


def get_target_sample_id(paired_sample_IDs: str, target_sample_type: str) -> str:
    """
    Extract the sample ID matching a target type from a comma-separated list.

    Parameters
    ----------
    paired_sample_IDs : str
        Comma-separated TCGA barcode strings (e.g.,
        ``"TCGA-XX-XXXX-01A, TCGA-XX-XXXX-11A"``).
    target_sample_type : str
        Desired sample type (``"T"``, ``"N"``, or ``"C"``).

    Returns
    -------
    str
        The first barcode whose type matches ``target_sample_type``.

    Raises
    ------
    ValueError
        If no barcode in the list matches the requested type.
    """
    paired_sample_IDs_list = paired_sample_IDs.split(",")
    for sample_ID in paired_sample_IDs_list:
        sample_ID = sample_ID.strip()
        sample_type = tcga_sample_type(sample_ID)
        if sample_type == target_sample_type:
            return sample_ID
    raise ValueError("No matching sample type found.")


def read_tcga_ascat3_cnv_file_sheet(
    file_path: str,
    file_suffix: str = "ascat3.gene_level_copy_number.v36.tsv",
) -> pd.DataFrame:
    """
    Read a TCGA ASCAT3 file sheet and extract tumor/normal sample IDs.

    Filters rows whose ``File Name`` column contains ``file_suffix``,
    then derives ``tumor_sample_ID`` and ``normal_sample_ID`` from the
    paired ``Sample ID`` field.

    Parameters
    ----------
    file_path : str
        Path to a tab-separated file sheet downloaded from the GDC portal.
    file_suffix : str, default "ascat3.gene_level_copy_number.v36.tsv"
        Substring used to filter relevant file rows.

    Returns
    -------
    pd.DataFrame
        The filtered file sheet with added ``tumor_sample_ID`` and
        ``normal_sample_ID`` columns.
    """
    file_sheet = pd.read_csv(file_path, sep="\t", header=0)
    file_sheet = file_sheet[
        file_sheet["File Name"].str.contains(file_suffix, regex=True)
    ].copy()
    file_sheet["tumor_sample_ID"] = file_sheet["Sample ID"].apply(
        lambda x: get_target_sample_id(x, "T")
    )
    file_sheet["normal_sample_ID"] = file_sheet["Sample ID"].apply(
        lambda x: get_target_sample_id(x, "N")
    )
    return file_sheet


def read_cnv_files(base_dir: str, file_sheet: pd.DataFrame) -> pd.DataFrame:
    """
    Read and concatenate per-sample CNV files listed in a file sheet.

    Iterates over ``file_sheet``, reads each tab-separated CNV file from
    ``base_dir``, tags rows with the tumor sample ID, drops rows with
    missing values, and concatenates everything into a single long-format
    DataFrame.

    Parameters
    ----------
    base_dir : str
            Directory containing the individual CNV files.
    file_sheet : pd.DataFrame
            DataFrame with at least ``File Name`` and ``tumor_sample_ID``
            columns (as produced by :func:`read_tcga_ascat3_cnv_file_sheet`).

    Returns
    -------
    pd.DataFrame
            Concatenated long-format DataFrame of all samples with an added
            ``sample_ID`` column.
    """
    all_samples = []
    for _, row in file_sheet.iterrows():
        tumor_sample_ID = row["tumor_sample_ID"]
        path = os.path.join(base_dir, row["File Name"])
        cnv_df = pd.read_csv(path, sep="\t")
        cnv_df["sample_ID"] = tumor_sample_ID
        cnv_df = cnv_df.dropna()
        all_samples.append(cnv_df)
    all_sample_df = pd.concat(all_samples, axis=0)
    return all_sample_df


TCGA_sample_type = deprecated_alias(
    tcga_sample_type, "TCGA_sample_type()", "tcga_sample_type()"
)
get_target_sample_ID = deprecated_alias(
    get_target_sample_id, "get_target_sample_ID()", "get_target_sample_id()"
)
read_TCGA_ASCAT3_CNV_file_sheet = deprecated_alias(
    read_tcga_ascat3_cnv_file_sheet,
    "read_TCGA_ASCAT3_CNV_file_sheet()",
    "read_tcga_ascat3_cnv_file_sheet()",
)
