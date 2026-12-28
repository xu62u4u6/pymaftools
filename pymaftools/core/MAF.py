from __future__ import annotations

import gzip
import json
import os
import warnings
from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .._deprecation import DeprecatedClassAttribute, warn_deprecated
from . import maf_io
from .PivotTable import PivotTable
from .SmallVariationTable import SmallVariationTable
from .variant_groups import FUNCTIONAL_GROUP, FUNCTIONAL_ORDER

if TYPE_CHECKING:
    from ..plot.MafPlot import MafPlot
    from .SampleManifest import SampleManifest
    from .TMBAudit import TMBAudit
    from .VariantClassCountTable import VariantClassCountTable


def _record_missing_classes(events: pd.DataFrame, *, stacklevel: int) -> pd.DataFrame:
    """Label missing classes ``"Unknown"`` so a matrix cannot read them as wild type.

    Returns ``events`` itself when nothing is missing, otherwise a copy, and
    warns with the number of affected events that have a gene to be placed in.
    """
    if "Variant_Classification" not in events.columns:
        return events
    missing = maf_io.missing_class_mask(events["Variant_Classification"])
    if not missing.any():
        return events
    if "Hugo_Symbol" in events.columns:
        count = int((missing & events["Hugo_Symbol"].notna()).sum())
    else:
        count = int(missing.sum())
    events = events.copy()
    events["Variant_Classification"] = maf_io.label_missing_classes(
        events["Variant_Classification"]
    )
    if count:
        warnings.warn(
            f"{count} event(s) have a missing or blank Variant_Classification; "
            "they are counted as mutated with class 'Unknown'. Fill "
            "Variant_Classification in the input (e.g. re-annotate with vcf2maf) "
            "to classify them.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
    return events


@lru_cache(maxsize=1)
def _load_variant_classification_aliases() -> dict[str, str]:
    """Load non-GDC -> GDC Variant_Classification aliases from bundled JSON."""
    payload = json.loads(
        (
            files("pymaftools") / "data" / "variant_classification_aliases.json"
        ).read_text(encoding="utf-8")
    )
    return dict(payload.get("aliases", {}))


def _composite_index(frame: pd.DataFrame, columns: list[str]) -> pd.Index:
    """Join ``columns`` into a ``"|"``-separated string index.

    Column-wise equivalent of
    ``frame[columns].apply(lambda row: "|".join(row.astype(str)), axis=1)``:
    every column is converted with ``astype(str)`` (so ``<NA>`` and ``Int64``
    coordinates render exactly as before) and the columns are concatenated
    once, instead of building a Series per row. About 3x faster on large
    cohorts; the resulting labels are identical.
    """
    parts = [frame[column].astype(str) for column in columns]
    if not parts:
        raise ValueError("At least one column is required to build the index.")
    joined = parts[0].str.cat(parts[1:], sep="|") if len(parts) > 1 else parts[0]
    return pd.Index(joined.to_numpy(dtype=object), dtype=object)


def _chromosome_sort_key(chromosome: object) -> tuple[int, str]:
    """Return a natural human-genome sort key for a chromosome label."""
    label = str(chromosome)
    normalized = label[3:] if label.lower().startswith("chr") else label
    normalized = normalized.upper()
    if normalized.isdigit() and 1 <= int(normalized) <= 22:
        return (int(normalized), "")
    special = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return (special.get(normalized, 99), normalized)


_VARIANT_KEY = [
    "sample_ID",
    "Chromosome",
    "Start_Position",
    "Reference_Allele",
    "Tumor_Seq_Allele2",
]
"""Columns that identify one variant in one sample, whatever gene annotates it."""


def _canonical_variant_classifications(classes: pd.Series) -> pd.Series:
    """Resolve non-GDC ``Variant_Classification`` aliases without mutating values."""
    alias_map = _load_variant_classification_aliases()
    text = classes.astype(str)
    return text.map(alias_map).fillna(text)


def _less_damaging_copies(events: pd.DataFrame, key: pd.DataFrame) -> pd.Index:
    """Return the index of rows to drop so that one row per ``key`` remains.

    A nonsynonymous class is retained over any other, so ``Splice_Region``
    cannot replace a ``Missense_Mutation`` although its group ranks higher.
    Non-GDC ``Variant_Classification`` aliases are resolved via the bundled
    alias table for severity ranking without changing the stored label.
    Then the most damaging functional group wins, then an annotated class over a
    missing or ``"Unknown"`` one. Remaining ties are broken by the class, the
    gene and every other column as text, never by row order.
    """
    key = key[key.duplicated(keep=False)]
    if key.empty:
        return key.index
    leading = [
        column
        for column in ("Variant_Classification", "Hugo_Symbol")
        if column in events.columns
    ]
    others = sorted(set(events.columns) - set(leading), key=str)
    text = events.loc[key.index, [*leading, *others]].astype(str)
    ranking = [text[column] for column in text.columns]
    if "Variant_Classification" in leading:
        classes = events.loc[key.index, "Variant_Classification"]
        unannotated = maf_io.missing_class_mask(classes) | classes.eq("Unknown")
        canonical = _canonical_variant_classifications(text["Variant_Classification"])
        group = canonical.map(FUNCTIONAL_GROUP).fillna("Other")
        ranking = [
            ~canonical.isin(MAF.nonsynonymous_types),
            group.map(FUNCTIONAL_ORDER.index),
            unannotated,
            *ranking,
        ]
    ranked = pd.concat(ranking, axis=1, ignore_index=True)
    ranked = ranked.sort_values(list(ranked.columns), kind="stable").index
    return ranked[key.loc[ranked].duplicated(keep="first")]


def _unify_chromosome_names(key: pd.DataFrame) -> pd.DataFrame:
    """Return ``key`` with one spelling per chromosome (``chr1`` and ``1``)."""

    def chromosome_name(label: object) -> object:
        rank, name = _chromosome_sort_key(label)
        return name if rank == 99 else rank

    chromosomes = key["Chromosome"].astype(object)
    names = {label: chromosome_name(label) for label in chromosomes.unique()}
    return pd.DataFrame(key).assign(Chromosome=chromosomes.map(names))


def _repeated_variant_rows(events: pd.DataFrame) -> pd.Index:
    """Return the index of rows repeating a variant already represented.

    One row is retained per :data:`_VARIANT_KEY`; the choice depends only on
    row content, never on row order (see :meth:`MAF.calculate_tmb_audit`).
    """
    missing_columns = [c for c in _VARIANT_KEY if c not in events.columns]
    if missing_columns:
        raise ValueError(
            f"MAF is missing column(s) {missing_columns} needed to recognise "
            f"repeated variants for TMB. Required: {_VARIANT_KEY}. Add them, or pass "
            "deduplicate=False if every row is already a distinct variant."
        )
    key = events[_VARIANT_KEY]
    incomplete = key.isna()
    if incomplete.any().any():
        raise ValueError(
            f"{int(incomplete.any(axis=1).sum())} event(s) counted for TMB have "
            "missing values in "
            f"{incomplete.columns[incomplete.any()].tolist()}, so repeated variants "
            "cannot be recognised. Fill or drop those rows, or pass "
            "deduplicate=False if every row is already a distinct variant."
        )
    return _less_damaging_copies(events, _unify_chromosome_names(key))


def repeated_variants(events: pd.DataFrame) -> np.ndarray:
    """Flag rows repeating a variant that another row of the sample represents.

    A variant annotated to several genes or transcripts has several rows. To
    count variants regardless of gene, count ``events[~repeated_variants(events)]``;
    gene-level results use every row.

    Identity and retained row are those of :meth:`MAF.calculate_tmb_audit`.
    Samples come from ``sample_ID``, else ``Tumor_Sample_Barcode``. A row
    without a complete identity cannot be recognised as a repeat and is not
    flagged; no row is when an identity column is absent.
    """
    sample_col = "sample_ID" if "sample_ID" in events else "Tumor_Sample_Barcode"
    columns = [sample_col, *_VARIANT_KEY[1:]]
    if not set(columns).issubset(events.columns):
        return np.zeros(len(events), dtype=bool)
    numbered = pd.DataFrame(events).copy(deep=False)
    numbered.index = pd.RangeIndex(len(numbered))
    key = _unify_chromosome_names(numbered[columns].dropna())
    return numbered.index.isin(_less_damaging_copies(numbered, key))


VAF_COLUMNS = (
    "VAF",
    "t_vaf",
    "Tumor_VAF",
    "tumor_f",
    "tumor_vaf",
    "i_TumorVAF_WU",
    "i_TumorVAF",
)
"""Tumor VAF columns tried, in order, when read counts are unavailable."""


def resolve_vaf(
    events: pd.DataFrame, vaf_col: str | None = None, *, stacklevel: int = 1
) -> pd.Series:
    """Return the tumor VAF of each event as a fraction.

    The single resolution order of the package: ``vaf_col`` if given, then
    ``t_alt_count / t_depth``, then ``t_alt_count / (t_alt_count +
    t_ref_count)``, then the first of :data:`VAF_COLUMNS`. Read counts come
    first because they are unambiguous; a generic ``AF`` column is never used
    because VEP stores population frequencies there.

    A VAF column whose 95th percentile exceeds 1 is taken as percent and
    divided by 100, with a warning. Fewer values above 1 are reported but left
    unchanged, so one outlier cannot rescale a column of fractions.
    """
    stacklevel += 1
    if vaf_col is not None:
        if vaf_col not in events.columns:
            raise ValueError(
                f"MAF is missing requested vaf column {vaf_col!r}; "
                f"available columns: {list(events.columns)}."
            )
        column = vaf_col
    else:

        def numbers(name: str) -> pd.Series:
            return pd.to_numeric(events[name], errors="coerce")

        if {"t_alt_count", "t_depth"}.issubset(events.columns):
            depth = numbers("t_depth")
            return numbers("t_alt_count") / depth.where(depth > 0)
        if {"t_alt_count", "t_ref_count"}.issubset(events.columns):
            depth = numbers("t_alt_count") + numbers("t_ref_count")
            return numbers("t_alt_count") / depth.where(depth > 0)
        column = next((name for name in VAF_COLUMNS if name in events.columns), None)
        if column is None:
            raise ValueError(
                "Cannot compute VAF: no ('t_alt_count', 't_depth'/'t_ref_count') "
                f"or explicit tumor VAF ({'/'.join(map(repr, VAF_COLUMNS))}) "
                "columns found (generic 'AF' is ignored because VEP uses it for "
                "population allele frequency). Pass vaf_col=... explicitly; "
                f"available columns: {list(events.columns)}."
            )

    vaf = pd.to_numeric(events[column], errors="coerce")
    above_one = int((vaf > 1).sum())
    if not above_one:
        return vaf
    if vaf.quantile(0.95) > 1:
        warnings.warn(
            f"VAF column {column!r} looks like percent (95th percentile "
            f"{vaf.quantile(0.95):.3g}, maximum {vaf.max():.3g}); dividing it by "
            "100. Convert the column to fractions in [0, 1] to silence this.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return vaf / 100
    warnings.warn(
        f"VAF column {column!r} has {above_one} value(s) above 1 (maximum "
        f"{vaf.max():.3g}) but is otherwise in [0, 1]; it was read as fractions "
        "and not rescaled. Check those rows, or divide the column by 100 if it "
        "is in percent.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return vaf


def _describe_transcripts(mutations: pd.DataFrame) -> dict[str, str]:
    """Map each transcript ID to its mutation count and protein length.

    Most mutated first; rows without an ID come last as ``"no transcript ID"``.
    """
    entries = []
    for transcript_id, rows in mutations.groupby("transcript_id", dropna=False):
        lengths = sorted(rows["length"].dropna().astype(int).unique())
        size = f"{'/'.join(map(str, lengths))} aa" if lengths else "unknown length"
        blank = pd.isna(transcript_id)
        name = "no transcript ID" if blank else transcript_id
        entries.append((blank, -len(rows), name, f"{len(rows)} mutation(s), {size}"))
    return {name: description for _, _, name, description in sorted(entries)}


def _drop_provisional_superfamilies(domains: pd.DataFrame) -> pd.DataFrame:
    """Drop provisional rows of one protein that overlap a curated domain.

    NCBI's provisional models (PHA/PRK/PTZ/PLN...) mostly describe a whole
    protein family: ``PHA03098`` spans 80% of KEAP1 and hides its BTB domain.
    One that overlaps no other domain is kept, so a protein with only
    provisional rows keeps them all.
    """
    provisional = pd.Series(False, index=domains.index)
    for column in ("pfam", "domain.anno"):
        if column in domains.columns:
            provisional |= (
                domains[column].astype("string").str.contains("Provisional", na=False)
            )
    curated = domains[~provisional]
    overlaps_curated = pd.Series(
        [
            bool(((curated["Start"] <= end) & (curated["End"] >= start)).any())
            for start, end in zip(domains["Start"], domains["End"])
        ],
        index=domains.index,
        dtype=bool,
    )
    return domains[~(provisional & overlaps_curated)]


def _select_transcript(
    mutations: pd.DataFrame, gene: str, requested: str | None
) -> tuple[pd.DataFrame, str | None, dict[str, int]]:
    """Return the ``mutations`` of ``gene`` on one transcript, its ID, and the
    number of mutations left out as ``{reason: count}``.

    Each transcript has its own amino-acid coordinates, so positions are never
    combined across them. Only transcripts with an amino-acid position are
    candidates. The ID is ``None`` when the MAF names no transcript.
    Warnings point three frames up (the caller of the public method).
    """
    placed = mutations["position"].notna()
    ids = mutations["transcript_id"]
    if ids[placed].isna().all():
        if requested is not None and placed.any():
            raise ValueError(
                f"transcript={requested!r} cannot be applied: the MAF has no "
                f"transcript ID for {gene} (looked in "
                f"{', '.join(maf_io.TRANSCRIPT_COLUMNS)}). Omit transcript=, or "
                "add a Transcript_ID column."
            )
        return mutations, None, {}

    unversioned = ids.map(maf_io.unversioned_transcript)
    transcripts = _describe_transcripts(mutations[placed])
    listing = "\n  ".join(f"{name}: {text}" for name, text in transcripts.items())

    if requested is not None:
        base = maf_io.unversioned_transcript(requested)
        chosen = unversioned.eq(base) if requested == base else ids.eq(requested)
        if not (chosen & placed).any():
            # A versioned request also fits rows that state no version.
            chosen = ids.eq(base)
        if not (chosen & placed).any():
            raise ValueError(
                f"{gene} has no mutation with an amino-acid position on transcript "
                f"{requested!r}. Its transcripts in this MAF:\n  {listing}\n"
                "Pass one of them, e.g. maf.plot.lollipop("
                f"{gene!r}, transcript={next(iter(transcripts))!r})."
            )
    else:
        candidates = unversioned[placed].dropna().unique()
        canonical = unversioned[placed & mutations["canonical"]].dropna().unique()
        if len(candidates) > 1 and len(canonical) != 1:
            raise ValueError(
                f"{gene} is annotated on {len(candidates)} transcripts, whose "
                "amino-acid positions cannot be combined, and CANONICAL == 'YES' "
                f"does not single one out:\n  {listing}\n"
                "Choose one, e.g. maf.plot.lollipop("
                f"{gene!r}, transcript={next(iter(transcripts))!r})."
            )
        chosen = unversioned.eq((candidates if len(candidates) == 1 else canonical)[0])

    versions = ids[chosen].unique()
    transcript = versions[0] if len(versions) == 1 else unversioned[chosen].iloc[0]

    not_chosen = mutations[placed & ~chosen]
    n_without_id = int(not_chosen["transcript_id"].isna().sum())
    left_out = {
        "on other transcripts": len(not_chosen) - n_without_id,
        "without a transcript ID": n_without_id,
    }
    left_out = {reason: count for reason, count in left_out.items() if count}
    if requested is None and left_out:
        others = _describe_transcripts(not_chosen)
        if len(candidates) > 1:
            choice = f"the canonical transcript {transcript}"
            fix = (
                "To draw another transcript, call e.g. maf.plot.lollipop("
                f"{gene!r}, transcript={next(iter(others))!r})."
            )
        else:
            choice = f"transcript {transcript}"
            fix = "Fill in the missing transcript IDs to include them."
        warnings.warn(
            f"{gene}: using {choice} and leaving out {len(not_chosen)} of "
            f"{int(placed.sum())} mutation(s), whose amino-acid positions belong to "
            "another or an unknown transcript ("
            + "; ".join(f"{name}: {text}" for name, text in others.items())
            + f"). {fix}",
            UserWarning,
            stacklevel=4,
        )
    return mutations[chosen], transcript, left_out


class MAF(pd.DataFrame):
    """
    A pandas DataFrame subclass for Mutation Annotation Format (MAF) files.

    Provides methods to read, filter, merge, and convert MAF data commonly
    used in cancer genomics pipelines.
    """

    # Preserve builder-attached per-sample provenance as pandas propagates a
    # MAF through filtering and concatenation.  Raw MAFs are not PivotTables,
    # so this remains private until conversion to a gene-level table.
    _metadata = ["_sample_metadata", "_ingest_report", "_sample_manifest"]

    index_col = [
        "Hugo_Symbol",
        "Start_Position",
        "End_Position",
        "Reference_Allele",
        "Tumor_Seq_Allele1",
        "Tumor_Seq_Allele2",
    ]
    """list[str]: Default columns used to build the row index."""

    # GDC MAF file fields:
    # https://docs.gdc.cancer.gov/Encyclopedia/pages/Mutation_Annotation_Format_TCGAv2/

    valid_variant_classification = [
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "In_Frame_Del",
        "In_Frame_Ins",
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Silent",
        "Splice_Site",
        "Translation_Start_Site",
        "Nonstop_Mutation",
        "Splice_Region",
        "3'UTR",
        "3'Flank",
        "5'UTR",
        "5'Flank",
        "IGR",
        "Intron",
        "RNA",
        "Targeted_Region",
    ]
    """list[str]: All recognised variant classification labels."""

    # Deprecated misspelling retained for callers written against <=0.4.
    vaild_variant_classfication = DeprecatedClassAttribute(
        "valid_variant_classification",
        "MAF.vaild_variant_classfication",
        "MAF.valid_variant_classification",
    )

    nonsynonymous_types = [
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "In_Frame_Del",
        "In_Frame_Ins",
        "Missense_Mutation",
        "Nonsense_Mutation",
        "Splice_Site",
        "Translation_Start_Site",
        "Nonstop_Mutation",
    ]
    """list[str]: Variant classifications considered nonsynonymous."""

    @staticmethod
    def _count_leading_comment_lines(
        maf_path: str | os.PathLike,
        comment: str = "#",
    ) -> int:
        """
        Count the consecutive comment lines at the top of a MAF file.

        MAF files may begin with zero, one (e.g. the GDC ``#version 2.4``
        line), or several ``#``-prefixed comment lines before the column
        header.  This helper reports how many such lines to skip so the
        header row is parsed correctly regardless of file flavour.

        Parameters
        ----------
        maf_path : str or os.PathLike
            Path to the MAF file.
        comment : str, default "#"
            Prefix that marks a comment line.

        Returns
        -------
        int
            Number of leading comment lines to skip.
        """
        n = 0
        path = os.fspath(maf_path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, mode="rt", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(comment):
                    n += 1
                else:
                    break
        return n

    @staticmethod
    def _detect_delimiter(
        maf_path: str | os.PathLike,
        *,
        skiprows: int = 0,
    ) -> str:
        """Detect a comma- or tab-delimited MAF header.

        Detection is deliberately limited to the two formats supported by
        :meth:`read_maf`.  Inspecting the header instead of the data rows avoids
        treating punctuation inside annotations as a delimiter.
        """
        path = os.fspath(maf_path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, mode="rt", encoding="utf-8") as handle:
            for _ in range(skiprows):
                next(handle, None)
            header = next(handle, "").rstrip("\r\n")

        if not header:
            raise ValueError(f"MAF file '{maf_path}' has no column header.")

        tab_count = header.count("\t")
        comma_count = header.count(",")
        if tab_count and not comma_count:
            return "\t"
        if comma_count and not tab_count:
            return ","
        if tab_count > comma_count:
            return "\t"
        if comma_count > tab_count:
            return ","
        raise ValueError(
            f"Could not detect whether MAF file '{maf_path}' is comma- or "
            "tab-delimited; pass sep=',' or sep='\\t' explicitly."
        )

    @classmethod
    def read_maf(
        cls,
        maf_path: str | os.PathLike,
        sample_ID: str | None = None,
        preffix: str = "",
        suffix: str = "",
        sample_col: str = "Tumor_Sample_Barcode",
        sep: str | None = None,
        *,
        validate: Literal["strict", "warn", "off"] = "strict",
        deduplicate: bool = False,
    ) -> MAF:
        """
        Read a MAF file and return a MAF object.

        Inputs from GDC, cBioPortal, vcf2maf, Funcotator/Oncotator and
        maftools example data are accepted.  Everything the reader detects or
        changes is recorded in :attr:`MAF.ingest_report`
        (``print(maf.ingest_report)``), so nothing is altered silently:

        - leading ``#`` comment lines (GDC ``#version gdc-1.0.0``, Funcotator
          ``##`` blocks) are skipped; ``.gz`` is decompressed; comma- or
          tab-delimited headers are detected unless ``sep`` is given;
        - case variants of standard columns are renamed
          (``End_position`` -> ``End_Position``);
        - identifier columns (sample barcodes, ``Chromosome``,
          ``Hugo_Symbol``, alleles) are kept as text, so ``"001"`` stays
          ``"001"`` and a chromosome column never mixes ``int`` and ``str``;
          ``Start_Position``/``End_Position`` are nullable integers;
        - a missing ``Tumor_Seq_Allele1`` is filled from
          ``Reference_Allele`` (it is only used to build the row index).

        Problems that would silently change results are audited: blank
        ``Hugo_Symbol``, duplicate events, mixed genome builds, mixed
        ``chr``/no-``chr`` naming and the legacy allele layout (alternate
        allele in ``Tumor_Seq_Allele1``).  ``validate`` decides what happens
        when one is found.

        Sample identity is resolved as follows:

        - If ``sample_ID`` is given, every row is assigned that single value
          (treats the whole file as one sample).
        - Otherwise the per-row value of ``sample_col``
          (``Tumor_Sample_Barcode`` by default) is used, so a standard
          multi-sample MAF keeps its samples distinct.

        Parameters
        ----------
        maf_path : str or os.PathLike
            Path to the MAF file (optionally ``.gz``).
        sample_ID : str or None, default None
            Sample identifier to assign to all rows.  When ``None`` the
            ``sample_col`` column is used instead.
        preffix : str, default ""
            Prefix prepended to each sample ID.
        suffix : str, default ""
            Suffix appended to each sample ID.
        sample_col : str, default "Tumor_Sample_Barcode"
            Column holding the per-row sample identifier, used when
            ``sample_ID`` is ``None``.
        sep : {``,`` , ``\\t``} or None, default None
            Input delimiter. When ``None``, inspect the first non-comment
            header line and detect comma- or tab-delimited input.
        validate : {"strict", "warn", "off"}, default "strict"
            ``"strict"`` raises :class:`MAFValidationError` listing every
            problem found; ``"warn"`` loads the data unchanged and emits one
            warning; ``"off"`` only records problems in the report.
        deduplicate : bool, default False
            Keep one row per event (same sample, chromosome, gene, positions
            and alleles) instead of reporting duplicates as a problem. The row
            with the most damaging ``Variant_Classification`` is kept, ranked as
            in :meth:`calculate_tmb_audit`; ties are broken by row content,
            never by row order. The report gives the number of dropped rows and
            how many of them had another class than the row kept.

        Returns
        -------
        MAF
            A MAF DataFrame with a composite index built from ``index_col``
            and the :class:`IngestReport` in :attr:`ingest_report`.

        Raises
        ------
        ValueError
            If required columns are missing, or ``sample_ID`` is ``None`` and
            ``sample_col`` is not present.
        MAFValidationError
            Under ``validate="strict"`` when an audited problem is found.
        """
        if validate not in maf_io.VALIDATION_MODES:
            raise ValueError(
                f"validate must be one of {maf_io.VALIDATION_MODES}, got {validate!r}."
            )
        comment_lines = maf_io.read_leading_comments(maf_path)
        skiprows = len(comment_lines)
        detected_sep = cls._detect_delimiter(maf_path, skiprows=skiprows)
        if sep is None:
            sep = detected_sep
        elif sep not in {",", "\t"}:
            raise ValueError("sep must be ',' or '\\t'.")

        header_columns = maf_io.split_header(
            maf_io.read_header_line(maf_path, skiprows), sep
        )
        report = maf_io.IngestReport(
            path=os.fspath(maf_path),
            source=maf_io.detect_source(comment_lines, header_columns),
            delimiter=sep,
            comment_lines=skiprows,
            renamed_columns=maf_io.resolve_column_aliases(header_columns),
        )
        report.record_fingerprint()
        maf = cls(
            maf_io.read_typed_table(
                maf_path, skiprows=skiprows, sep=sep, header_columns=header_columns
            )
        )

        if "Tumor_Seq_Allele1" not in maf.columns and "Reference_Allele" in maf.columns:
            maf["Tumor_Seq_Allele1"] = maf["Reference_Allele"]
            report.filled_columns["Tumor_Seq_Allele1"] = (
                "copied from Reference_Allele (index only)"
            )

        missing_index_columns = [
            column for column in cls.index_col if column not in maf.columns
        ]
        if missing_index_columns:
            if sep != detected_sep:
                expected = "comma" if detected_sep == "," else "tab"
                received = "comma" if sep == "," else "tab"
                raise ValueError(
                    f"Delimiter mismatch for MAF file '{maf_path}': the header "
                    f"appears {expected}-delimited, but sep selected {received}-"
                    "delimited parsing. Remove sep to auto-detect it or pass the "
                    "matching delimiter explicitly."
                )
            raise ValueError(
                f"MAF file '{maf_path}' is missing required column(s): "
                f"{missing_index_columns}. Required: {cls.index_col} "
                "(Tumor_Seq_Allele1 may be absent if Reference_Allele is present)."
            )
        if sample_ID is not None:
            maf["sample_ID"] = f"{preffix}{sample_ID}{suffix}"
        elif sample_col in maf.columns:
            barcodes = maf[sample_col].astype(str)
            placeholders = sorted(
                set(barcodes.unique()) & maf_io.PLACEHOLDER_SAMPLE_IDS
            )
            report.placeholder_sample_ids = placeholders
            maf["sample_ID"] = preffix + barcodes + suffix
        else:
            raise ValueError(
                f"sample_ID not provided and column '{sample_col}' not found "
                f"in {maf_path}; pass sample_ID explicitly or set sample_col."
            )

        blank_genes = maf["Hugo_Symbol"].isin(maf_io.BLANK_GENE_VALUES)
        maf.loc[blank_genes, "Hugo_Symbol"] = pd.NA

        event_keys = ["sample_ID", "Chromosome", *cls.index_col]
        if deduplicate:
            present_keys = [key for key in event_keys if key in maf.columns]
            dropped = _less_damaging_copies(maf, maf[present_keys])
            report.dropped_duplicate_rows = len(dropped)
            report.dropped_conflicting_class_rows = maf_io.count_class_conflicts(
                maf, dropped, key_columns=present_keys
            )
            maf = maf.drop(index=dropped)

        maf_io.audit_events(
            maf,
            report,
            key_columns=event_keys,
            known_classifications=cls.valid_variant_classification,
        )
        maf_io.summarize_issues(report, deduplicate=deduplicate)
        report.n_rows = len(maf)
        report.n_samples = int(maf["sample_ID"].nunique())

        if report.issues and validate == "strict":
            raise maf_io.MAFValidationError(
                f"MAF file '{maf_path}' has input problem(s) that would change "
                "results:\n  - "
                + "\n  - ".join(report.issues)
                + "\nFix the file, or pass validate='warn' to load it anyway "
                "(see the error's .report for the full ingest report).",
                report,
            )
        if report.issues and validate == "warn":
            warnings.warn(
                f"MAF file '{maf_path}' has input problem(s): "
                + " | ".join(report.issues),
                UserWarning,
                stacklevel=2,
            )

        maf.index = _composite_index(maf, cls.index_col)
        maf = cls(maf)
        maf._ingest_report = report
        maf._carry_input_fingerprint(maf)
        return maf

    @property
    def ingest_report(self) -> maf_io.IngestReport | None:
        """What :meth:`read_maf` detected, changed and found (``None`` for a
        MAF built in memory)."""
        return getattr(self, "_ingest_report", None)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialise a MAF DataFrame.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to ``pd.DataFrame.__init__``.
        **kwargs : Any
            Keyword arguments forwarded to ``pd.DataFrame.__init__``.
        """
        super().__init__(*args, **kwargs)

    @property
    def _constructor(self) -> type[MAF]:
        """
        Return the constructor for this subclass.

        Returns
        -------
        type[MAF]
            The MAF class, ensuring pandas operations return MAF instances.
        """
        # make sure returned object is MAF type
        return MAF

    @property
    def plot(self) -> "MafPlot":
        """
        Access MAF-level plotting functionality.

        Returns
        -------
        MafPlot
            Plotting interface for raw MAF summaries, Ti/Tv, rainfall, VAF,
            and cohort comparison plots.
        """
        from ..plot.MafPlot import MafPlot

        return MafPlot(self)

    @property
    def sample_manifest(self) -> "SampleManifest | None":
        """Optional sample universe attached by builders (e.g. ``TCGAMutationBuilder``)."""
        return getattr(self, "_sample_manifest", None)

    @sample_manifest.setter
    def sample_manifest(self, value: "SampleManifest | None") -> None:
        if value is not None:
            from .SampleManifest import SampleManifest

            if not isinstance(value, SampleManifest):
                raise TypeError("sample_manifest must be a SampleManifest or None.")
        self._sample_manifest = value

    def normalize_variant_classifications(
        self,
        *,
        aliases: dict[str, str] | None = None,
        preserve_original_col: str | None = None,
    ) -> MAF:
        """Map non-GDC ``Variant_Classification`` aliases (e.g. Funcotator) to GDC labels.

        Uses the bundled ``pymaftools/data/variant_classification_aliases.json``
        table by default (mapping e.g. ``Start_Codon_SNP`` ->
        ``Translation_Start_Site``, ``De_novo_Start_InFrame`` ->
        ``In_Frame_Ins``), optionally merged with custom ``aliases``.

        Parameters
        ----------
        aliases : dict of str to str, optional
            Extra or overriding ``{source_label: canonical_label}`` mappings.
        preserve_original_col : str, optional
            If provided, copy the unmapped ``Variant_Classification`` values
            into this column before normalizing.

        Returns
        -------
        MAF
            A copy with normalized ``Variant_Classification`` labels.
        """
        if "Variant_Classification" not in self.columns:
            raise ValueError(
                "MAF is missing required 'Variant_Classification' column; "
                f"available columns: {list(self.columns)}."
            )
        mapping = _load_variant_classification_aliases()
        if aliases:
            mapping = {**mapping, **aliases}

        normalized = self.copy()
        if preserve_original_col is not None:
            normalized[preserve_original_col] = normalized["Variant_Classification"]
        normalized["Variant_Classification"] = normalized[
            "Variant_Classification"
        ].replace(mapping)
        return normalized

    def filter_maf(self, mutation_types: list[str]) -> MAF:
        """
        Filter rows by variant classification.

        Parameters
        ----------
        mutation_types : list[str]
            Variant classification values to keep.

        Returns
        -------
        MAF
            Filtered MAF containing only the specified mutation types.
        """
        vc = self["Variant_Classification"]
        keep_mask = vc.isin(mutation_types)
        n_missing = int((~keep_mask & maf_io.missing_class_mask(vc)).sum())
        if n_missing:
            warnings.warn(
                f"filter_maf() dropped {n_missing} event(s) with a missing or blank "
                "Variant_Classification. To keep them, set their class to 'Unknown' "
                "and include 'Unknown' in mutation_types.",
                UserWarning,
                stacklevel=2,
            )
        dropped_vc = vc[~keep_mask].dropna().astype(str)
        if not dropped_vc.empty:
            alias_map = _load_variant_classification_aliases()
            target_set = set(mutation_types)
            dropped_aliases = sorted(
                label
                for label in dropped_vc.unique()
                if alias_map.get(label) in target_set
            )
            if dropped_aliases:
                n_dropped = int(dropped_vc.isin(dropped_aliases).sum())
                warnings.warn(
                    f"filter_maf() dropped {n_dropped} event(s) with non-GDC "
                    f"Variant_Classification alias(es) {dropped_aliases} that map "
                    "to requested canonical classes. Call "
                    "maf.normalize_variant_classifications() before filter_maf() "
                    "to retain them.",
                    UserWarning,
                    stacklevel=2,
                )
        return self[keep_mask]

    @staticmethod
    def _resolve_qc_series(
        frame: pd.DataFrame,
        kind: Literal["depth", "gnomad"],
        explicit_col: str | None = None,
    ) -> pd.Series:
        """Resolve a numeric depth or population-AF Series from a MAF frame."""
        if explicit_col is not None:
            if explicit_col not in frame.columns:
                raise ValueError(
                    f"MAF is missing requested {kind} column {explicit_col!r}; "
                    f"available columns: {list(frame.columns)}."
                )
            return pd.to_numeric(frame[explicit_col], errors="coerce")

        if kind == "depth":
            for col in ("t_depth", "DP", "depth", "Tumor_Depth"):
                if col in frame.columns:
                    return pd.to_numeric(frame[col], errors="coerce")
            if {"t_alt_count", "t_ref_count"}.issubset(frame.columns):
                alt = pd.to_numeric(frame["t_alt_count"], errors="coerce")
                ref = pd.to_numeric(frame["t_ref_count"], errors="coerce")
                return alt + ref
            raise ValueError(
                "Cannot determine read depth: no 't_depth'/'DP'/'depth' column or "
                "('t_alt_count', 't_ref_count') columns found. Pass depth_col=... "
                f"explicitly; available columns: {list(frame.columns)}."
            )

        for col in ("gnomAD_AF", "gnomADg_AF", "gnomADe_AF", "MAX_AF", "ExAC_AF"):
            if col in frame.columns:
                return pd.to_numeric(frame[col], errors="coerce")
        raise ValueError(
            "Cannot filter by population allele frequency: no 'gnomAD_AF'/"
            "'gnomADg_AF'/'gnomADe_AF'/'MAX_AF'/'ExAC_AF' column found. Pass "
            f"gnomad_col=... explicitly; available columns: {list(frame.columns)}."
        )

    def filter_events(
        self,
        *,
        min_vaf: float | None = None,
        min_depth: float | None = None,
        max_gnomad_af: float | None = None,
        vaf_col: str | None = None,
        depth_col: str | None = None,
        gnomad_col: str | None = None,
    ) -> MAF:
        """Filter MAF events by VAF, sequencing depth, and population allele frequency.

        Missing values fail ``min_vaf`` and ``min_depth`` thresholds, whereas
        missing/absent gnomAD allele frequencies are treated as unseen (``0.0``)
        and retained under ``max_gnomad_af``.

        Parameters
        ----------
        min_vaf : float, optional
            Minimum tumor variant allele fraction (inclusive, in ``[0, 1]``).
            VAF comes from ``vaf_col``, else read counts, else a VAF column,
            exactly as in :func:`pymaftools.infer_vaf`; percent columns are
            converted to fractions with a warning.
        min_depth : float, optional
            Minimum tumor read depth (inclusive, ``>= 0``).
        max_gnomad_af : float, optional
            Maximum allowed population allele frequency (inclusive, in ``[0, 1]``).
        vaf_col, depth_col, gnomad_col : str, optional
            Explicit column names overriding standard MAF column auto-detection.

        Returns
        -------
        MAF
            Filtered MAF retaining events that pass every requested QC criterion.
        """
        if min_vaf is not None and not (0.0 <= min_vaf <= 1.0):
            raise ValueError(f"min_vaf must be in [0, 1], got {min_vaf}.")
        if min_depth is not None and min_depth < 0:
            raise ValueError(f"min_depth must be >= 0, got {min_depth}.")
        if max_gnomad_af is not None and not (0.0 <= max_gnomad_af <= 1.0):
            raise ValueError(f"max_gnomad_af must be in [0, 1], got {max_gnomad_af}.")

        keep = pd.Series(True, index=self.index)
        if min_vaf is not None:
            vaf = resolve_vaf(self, vaf_col, stacklevel=2)
            keep &= vaf.notna() & (vaf >= min_vaf)
        if min_depth is not None:
            depth = self._resolve_qc_series(self, "depth", depth_col)
            keep &= depth.notna() & (depth >= min_depth)
        if max_gnomad_af is not None:
            pop_af = self._resolve_qc_series(self, "gnomad", gnomad_col)
            keep &= pop_af.isna() | (pop_af <= max_gnomad_af)
        return self[keep]

    def _checked_tmb_classes(self, requested: Iterable[str]) -> list[str]:
        """Return ``requested`` as a list; reject typos that would count nothing."""
        if isinstance(requested, str):
            raise TypeError(
                "variant_classifications must be a list of class names, e.g. "
                f"[{requested!r}]."
            )
        requested = list(requested)
        if "Variant_Classification" not in self.columns:
            raise ValueError(
                "MAF is missing requested TMB filter column 'Variant_Classification'."
            )
        classes = self["Variant_Classification"]
        aliases = _load_variant_classification_aliases()
        known = {
            *self.valid_variant_classification,
            *aliases,
            *aliases.values(),
            *classes.dropna().unique(),
        }
        unknown = [name for name in requested if name not in known]
        if len(unknown) == len(requested):
            raise ValueError(
                f"No known class in variant_classifications={requested}, so every "
                "TMB would be 0. Names are case-sensitive; valid examples: "
                f"{self.nonsynonymous_types} (= MAF.nonsynonymous_types). Classes in "
                f"this MAF: {sorted(classes.dropna().astype(str).unique())}."
            )
        if unknown:
            warnings.warn(
                f"variant_classifications has unknown class(es) {unknown}, which "
                "match no event. Names are case-sensitive; valid classes: "
                f"{self.valid_variant_classification}.",
                UserWarning,
                stacklevel=3,
            )
        elif len(classes) and not classes.isin(requested).any():
            warnings.warn(
                "No event has a class in variant_classifications, so every TMB is "
                f"0. Classes in this MAF: "
                f"{sorted(classes.dropna().astype(str).unique())}. If they are not "
                "GDC names, call maf.normalize_variant_classifications() first.",
                UserWarning,
                stacklevel=3,
            )
        return requested

    def calculate_tmb_audit(
        self,
        sample_manifest: "SampleManifest | None" = None,
        *,
        callable_mb: float | None = None,
        callable_mb_col: str = "callable_mb",
        pass_col: str | None = None,
        pass_values: tuple[object, ...] = ("PASS",),
        somatic_col: str | None = None,
        somatic_values: tuple[object, ...] = ("Somatic", "SOMATIC", True),
        variant_classifications: list[str] | None = None,
        genome_build_col: str | None = None,
        expected_genome_build: str | None = None,
        min_vaf: float | None = None,
        min_depth: float | None = None,
        max_gnomad_af: float | None = None,
        vaf_col: str | None = None,
        depth_col: str | None = None,
        gnomad_col: str | None = None,
        deduplicate: bool = True,
    ) -> "TMBAudit":
        """Calculate TMB with an event-level inclusion and exclusion ledger.

        Callable territory is required: per sample in a ``SampleManifest``, or
        one ``callable_mb`` for a cohort sequenced with a single assay. Optional
        event filters are applied before the numerator is counted, and every
        excluded row retains a machine-readable reason.

        Parameters
        ----------
        sample_manifest : SampleManifest, optional
            Complete sample universe. Eligible samples with zero events remain
            in the output summary. Required unless ``callable_mb`` is given.
        callable_mb : float, optional
            Callable territory in megabases (not base pairs) shared by every
            sample, e.g. ``35.8``. The samples are those of ``sample_manifest``,
            else of the manifest attached to the MAF, else the samples with rows
            in the MAF; in the last case samples without any mutation are
            unknown and absent from the summary.
        callable_mb_col : str, default "callable_mb"
            Positive callable territory in megabases stored in the manifest.
        pass_col, somatic_col : str, optional
            Event columns used for quality and somatic-status filtering. A
            named column is required to exist; no undocumented guessing occurs.
        variant_classifications : list of str, optional
            Allowed ``Variant_Classification`` values. For nonsynonymous TMB,
            pass :attr:`MAF.nonsynonymous_types` explicitly. ``None`` counts
            every class and warns when that includes ``Silent`` or other classes
            that are not nonsynonymous.
        genome_build_col, expected_genome_build : str, optional
            Both must be provided together to enforce a single build.
        min_vaf, min_depth, max_gnomad_af : float, optional
            Optional event-level QC thresholds recorded in the ledger under
            exclusion reasons ``"low_vaf"``, ``"low_depth"``, and
            ``"population_af"``.
        vaf_col, depth_col, gnomad_col : str, optional
            Explicit column names for ``min_vaf``, ``min_depth``, and
            ``max_gnomad_af``.
        deduplicate : bool, default True
            Count each variant once per sample. Rows with the same
            ``sample_ID``, ``Chromosome``, ``Start_Position``,
            ``Reference_Allele`` and ``Tumor_Seq_Allele2`` are one variant,
            whichever genes or transcripts annotate it; ``chr1`` and ``1`` are
            the same chromosome. ``False`` counts every row that passes the
            filters.

        Returns
        -------
        TMBAudit
            Event ledger and per-sample TMB summary.

        Raises
        ------
        ValueError
            If neither ``sample_manifest`` nor ``callable_mb`` is given, or both
            define the territory; if no ``variant_classifications`` entry is a
            known class; or, with ``deduplicate=True``, if one of the identity
            columns is absent or is missing for an event that passes the filters.

        Warns
        -----
        UserWarning
            If classes that are not nonsynonymous are counted by default, a
            requested class is unknown, no event has a requested class, or the
            callable territory exceeds 3,500 Mb (more than the human genome,
            usually base pairs passed as megabases).

        Notes
        -----
        Duplicates are removed after all event filters, so a variant counts
        when *any* of its annotation rows passes: a variant that is missense in
        one gene and silent in an overlapping gene is one nonsynonymous
        mutation. Among passing rows the ledger retains a nonsynonymous class
        (:attr:`MAF.nonsynonymous_types`) over any other, then the most damaging
        functional group (``variant_groups.FUNCTIONAL_ORDER``), then an
        annotated class over a missing one, then the alphabetically first
        ``Variant_Classification`` and ``Hugo_Symbol``, then the remaining
        columns compared as text. The others are marked
        ``"duplicate_event"``. Neither the count nor the retained row depends
        on input row order.
        """
        from .SampleManifest import SampleManifest
        from .TMBAudit import TMBAudit

        if sample_manifest is None and callable_mb is None:
            raise ValueError(
                "calculate_tmb_audit() needs the callable territory. Either pass one "
                "value in megabases for every sample: "
                "maf.calculate_tmb_audit(callable_mb=35.8); or pass per-sample "
                "values: maf.calculate_tmb_audit(SampleManifest(df)), where df is "
                "indexed by sample_ID with the required columns 'patient_id', "
                f"'eligible' (bool) and {callable_mb_col!r}."
            )
        if sample_manifest is not None and not isinstance(
            sample_manifest, SampleManifest
        ):
            raise TypeError(
                "sample_manifest must be a SampleManifest. For one territory shared "
                "by every sample use maf.calculate_tmb_audit(callable_mb=35.8)."
            )
        if "sample_ID" not in self.columns:
            raise ValueError("MAF must contain sample_ID for auditable TMB.")
        if min_vaf is not None and not (0.0 <= min_vaf <= 1.0):
            raise ValueError(f"min_vaf must be in [0, 1], got {min_vaf}.")
        if min_depth is not None and min_depth < 0:
            raise ValueError(f"min_depth must be >= 0, got {min_depth}.")
        if max_gnomad_af is not None and not (0.0 <= max_gnomad_af <= 1.0):
            raise ValueError(f"max_gnomad_af must be in [0, 1], got {max_gnomad_af}.")

        if variant_classifications is not None:
            variant_classifications = self._checked_tmb_classes(variant_classifications)

        if sample_manifest is None:
            sample_manifest = self.sample_manifest
        if sample_manifest is not None:
            sample_manifest.validate_event_samples(self["sample_ID"])
            manifest = sample_manifest.eligible_frame()
            universe_source = "sample_manifest"
        else:
            if self["sample_ID"].isna().any():
                raise ValueError(
                    f"{int(self['sample_ID'].isna().sum())} event(s) have no "
                    "sample_ID; fill or drop them before calculating TMB."
                )
            samples = pd.Index(self["sample_ID"].astype(object).unique())
            manifest = pd.DataFrame(
                {"eligible": True}, index=samples.rename("sample_ID")
            )
            universe_source = "maf_events"

        if callable_mb is not None:
            if callable_mb_col in manifest.columns:
                raise ValueError(
                    f"The SampleManifest already has {callable_mb_col!r}; pass either "
                    "that column (sample_manifest=...) or callable_mb=..., not both."
                )
            if isinstance(callable_mb, (bool, np.bool_)) or not np.isscalar(
                callable_mb
            ):
                raise TypeError(
                    "callable_mb must be one number in megabases, got "
                    f"{type(callable_mb).__name__}. For per-sample values put them "
                    f"in a SampleManifest column {callable_mb_col!r}."
                )
            manifest[callable_mb_col] = callable_mb
        elif callable_mb_col not in manifest.columns:
            raise ValueError(
                f"SampleManifest must contain '{callable_mb_col}' for TMB. Add the "
                "column, or pass callable_mb=... for one value shared by every sample."
            )
        territory = pd.to_numeric(manifest[callable_mb_col], errors="coerce")
        invalid_territory = ~np.isfinite(territory.astype(float)) | (territory <= 0)
        if invalid_territory.any():
            raise ValueError(
                "Eligible samples must have positive callable territory; invalid "
                f"sample(s): {territory.index[invalid_territory].tolist()}."
            )
        if (territory > 3500).any():
            warnings.warn(
                f"Callable territory of {territory.max():,.0f} Mb exceeds the human "
                "genome (about 3,100 Mb), so TMB will be far too low. callable_mb is "
                "in megabases: if the value is in base pairs, divide it by 1e6 "
                "(35.8e6 bp -> 35.8).",
                UserWarning,
                stacklevel=2,
            )

        if (genome_build_col is None) != (expected_genome_build is None):
            raise ValueError(
                "genome_build_col and expected_genome_build must be provided together."
            )

        events = pd.DataFrame(self).copy().reset_index(drop=True)
        events["input_event_id"] = events.index
        events["included"] = True
        events["exclusion_reason"] = pd.Series(
            pd.NA, index=events.index, dtype="string"
        )

        def exclude(mask: pd.Series, reason: str) -> None:
            newly_excluded = events["included"] & mask.fillna(True)
            events.loc[newly_excluded, "included"] = False
            events.loc[newly_excluded, "exclusion_reason"] = reason

        for column in [pass_col, somatic_col, genome_build_col]:
            if column is not None and column not in events.columns:
                raise ValueError(
                    f"MAF is missing requested TMB filter column '{column}'."
                )

        if pass_col is not None:
            exclude(~events[pass_col].isin(pass_values), "quality_filter")
        if somatic_col is not None:
            exclude(~events[somatic_col].isin(somatic_values), "non_somatic")
        if variant_classifications is not None:
            exclude(
                ~events["Variant_Classification"].isin(variant_classifications),
                "variant_classification",
            )
        if genome_build_col is not None:
            exclude(
                events[genome_build_col].astype(str) != str(expected_genome_build),
                "genome_build",
            )
        if min_vaf is not None:
            vaf = resolve_vaf(events, vaf_col, stacklevel=2)
            exclude(vaf.isna() | (vaf < min_vaf), "low_vaf")
        if min_depth is not None:
            depth = self._resolve_qc_series(events, "depth", depth_col)
            exclude(depth.isna() | (depth < min_depth), "low_depth")
        if max_gnomad_af is not None:
            pop_af = self._resolve_qc_series(events, "gnomad", gnomad_col)
            exclude(pop_af.notna() & (pop_af > max_gnomad_af), "population_af")

        if deduplicate:
            included = events.loc[events["included"], self.columns]
            duplicate = pd.Series(
                events.index.isin(_repeated_variant_rows(included)), index=events.index
            )
            exclude(duplicate, "duplicate_event")

        if variant_classifications is None and "Variant_Classification" in events:
            counted = events.loc[events["included"], "Variant_Classification"]
            canonical = _canonical_variant_classifications(counted)
            other = counted[~canonical.isin(self.nonsynonymous_types)]
            if len(other):
                per_class = other.astype(object).fillna("missing").value_counts()
                warnings.warn(
                    f"{len(other)} of {len(counted)} events counted in the TMB "
                    "numerator are Silent or otherwise not nonsynonymous "
                    f"({per_class.to_dict()}). For nonsynonymous TMB pass "
                    "variant_classifications=MAF.nonsynonymous_types; to count other "
                    "classes on purpose, list them in variant_classifications.",
                    UserWarning,
                    stacklevel=2,
                )

        counts = (
            events.loc[events["included"], "sample_ID"]
            .value_counts()
            .reindex(manifest.index, fill_value=0)
            .astype(int)
        )
        summary = manifest.copy()
        summary["mutation_count"] = counts
        summary["callable_mb"] = territory
        summary["TMB"] = summary["mutation_count"] / summary["callable_mb"]
        summary["tmb_pass_col"] = pass_col
        summary["tmb_somatic_col"] = somatic_col
        summary["tmb_variant_policy"] = (
            "all"
            if variant_classifications is None
            else ",".join(sorted(variant_classifications))
        )
        summary["tmb_genome_build"] = expected_genome_build
        summary["tmb_deduplicated"] = deduplicate
        from ..provenance import Provenance, sample_universe

        report = self.ingest_report
        provenance = Provenance(
            analysis="MAF.calculate_tmb_audit",
            parameters={
                "callable_mb": None if callable_mb is None else float(callable_mb),
                "callable_mb_col": callable_mb_col,
                "pass_col": pass_col,
                "pass_values": list(pass_values),
                "somatic_col": somatic_col,
                "somatic_values": list(somatic_values),
                "variant_classifications": variant_classifications,
                "genome_build_col": genome_build_col,
                "expected_genome_build": expected_genome_build,
                "min_vaf": min_vaf,
                "min_depth": min_depth,
                "max_gnomad_af": max_gnomad_af,
                "vaf_col": vaf_col,
                "depth_col": depth_col,
                "gnomad_col": gnomad_col,
                "deduplicate": deduplicate,
            },
            inputs=(
                [{"path": report.path, "bytes": report.bytes, "sha256": report.sha256}]
                if report is not None and report.sha256 is not None
                else []
            ),
            sample_universe=sample_universe(manifest.index, source=universe_source),
        )
        return TMBAudit(events=events, summary=summary, provenance=provenance)

    @staticmethod
    def merge_mutations(column: pd.Series) -> str | bool:
        """
        Merge multiple mutations for a single gene–sample pair.

        If all values are ``False`` the result is ``False``.  When more than
        one non-false mutation exists the result is ``"Multi_Hit"``, following
        the maftools convention (see maftools issue #347).

        Parameters
        ----------
        column : pd.Series
            Series of variant classifications (or ``False``) for one
            gene–sample combination.

        Returns
        -------
        str or bool
            ``False`` if no mutation, a single classification string, or
            ``"Multi_Hit"`` when multiple mutations are present.
        """
        if (column == False).all():  # noqa: E712
            return False
        # If a gene has ≥2 mutations in a sample, mark as 'Multi_Hit' (even if types are the same).
        # Behavior aligned with maftools fix for issue #347: https://github.com/PoisonAlien/maftools/issues/347
        non_false_mutations = column[column != False]  # noqa: E712
        if len(non_false_mutations) > 1:
            return "Multi_Hit"
        elif len(non_false_mutations) == 1:
            return non_false_mutations.iloc[0]

    def to_gene_table(
        self,
        sample_manifest: "SampleManifest | None" = None,
        *,
        samples: Iterable[object] | None = None,
    ) -> "SmallVariationTable":
        """
        Create a gene-level (gene × sample) pivot table of variant classifications.

        This is the gene-level counterpart to :meth:`to_mutation_table` (one row
        per mutation); the name makes the granularity explicit. ``to_pivot_table``
        is a backward-compatible alias.

        The gene-by-sample matrix is built directly from the event table. This
        avoids materializing the much larger mutation-by-sample dense matrix;
        the direct path is essential for cohort-scale MAFs. Multiple events in
        one gene and sample are represented as ``"Multi_Hit"``.

        Every variant classification present is kept. If the MAF still holds
        non-coding or synonymous events (``Silent``, ``Intron``, UTR, ...) a
        ``UserWarning`` is emitted, because oncoplots and recurrence statistics
        usually expect ``maf.filter_maf(MAF.nonsynonymous_types)`` first.

        An event whose ``Variant_Classification`` is missing or blank is still a
        mutation: its cell is ``"Unknown"`` (``"Multi_Hit"`` with another event)
        and a ``UserWarning`` gives the number of such events. A non-empty class
        outside the GDC vocabulary keeps its own label.

        **Denominators.** An event table cannot list samples that were
        sequenced but have no called events, so mutation frequencies computed
        from it are only correct when the full sample universe is supplied,
        either as ``samples`` (a list of IDs) or as a ``SampleManifest``.
        Samples that have events but none placeable in a gene row (blank
        ``Hugo_Symbol``) are kept as all-``False`` columns with a warning,
        rather than silently disappearing.

        Parameters
        ----------
        sample_manifest : SampleManifest, optional
            Full, auditable sample universe (eligible samples become columns).
        samples : iterable of sample IDs, optional
            Full sample universe as plain IDs, including samples with zero
            events. Mutually exclusive with ``sample_manifest``.

        Returns
        -------
        SmallVariationTable
            Gene × sample matrix with gene-level feature_metadata.

        Raises
        ------
        ValueError
            If events belong to samples outside ``samples`` /
            ``sample_manifest``, or both are given.
        """
        from .SmallVariationTable import SmallVariationTable

        events, sample_universe = self._gene_table_events(
            sample_manifest, samples, caller="to_gene_table()"
        )
        grouped = events.groupby(["Hugo_Symbol", "sample_ID"], sort=True)[
            "Variant_Classification"
        ].agg(event_count="size", first_classification="first")
        grouped["classification"] = grouped["first_classification"].where(
            grouped["event_count"].eq(1), "Multi_Hit"
        )
        gene_matrix = grouped["classification"].unstack("sample_ID", fill_value=False)
        gene_matrix = gene_matrix.fillna(False)
        return self._finish_gene_table(
            SmallVariationTable(gene_matrix),
            events,
            sample_manifest,
            sample_universe,
            fill_value=False,
        )

    def to_variant_class_counts(
        self,
        sample_manifest: "SampleManifest | None" = None,
        *,
        samples: Iterable[object] | None = None,
    ) -> "VariantClassCountTable":
        """
        Gene × sample table of per-class variant counts, without ``Multi_Hit`` loss.

        Same rows, columns, metadata, sample universe, warnings and errors as
        :meth:`to_gene_table`, but each cell records how many events of every
        variant class the gene has in that sample (0, 1, 2, or 3 meaning 3 or
        more). A cell is non-zero exactly where :meth:`to_gene_table` is not
        ``False``. Built directly from the event table; the string table is
        never materialised.

        Missing or blank classes are counted under ``"Unknown"``, as in
        :meth:`to_gene_table`. So are non-empty classes outside the GDC
        vocabulary (with a warning), whereas the string table keeps their label.

        Query the result with its methods, e.g. ``table.has_truncating()``,
        ``table.hit_count(table.TRUNCATING_CLASSES) >= 2`` (two truncating
        events: a two-hit candidate, since a MAF has no phasing) or
        ``table.decode_cell("TP53", sample)``.

        Parameters
        ----------
        sample_manifest : SampleManifest, optional
            Full, auditable sample universe (eligible samples become columns).
        samples : iterable of sample IDs, optional
            Full sample universe as plain IDs, including samples with zero
            events. Mutually exclusive with ``sample_manifest``.

        Returns
        -------
        VariantClassCountTable
        """
        from . import class_counts
        from .VariantClassCountTable import VariantClassCountTable

        events, sample_universe = self._gene_table_events(
            sample_manifest, samples, caller="to_variant_class_counts()"
        )
        codes = class_counts.encode_events(
            events["Hugo_Symbol"], events["sample_ID"], events["Variant_Classification"]
        )
        matrix = codes.unstack("sample", fill_value=np.uint64(0))
        matrix.index.name = "Hugo_Symbol"
        matrix.columns.name = "sample_ID"
        return self._finish_gene_table(
            VariantClassCountTable(matrix),
            events,
            sample_manifest,
            sample_universe,
            fill_value=0,
        )

    def _gene_table_events(
        self,
        sample_manifest: "SampleManifest | None",
        samples: Iterable[object] | None,
        *,
        caller: str,
    ) -> "tuple[pd.DataFrame, pd.Index | None]":
        """Validate gene-table inputs; return the events and the sample universe.

        Shared by :meth:`to_gene_table` and :meth:`to_variant_class_counts` so
        both report the same warnings and errors. Warnings point at the
        caller's caller (``stacklevel=3``).
        """
        if sample_manifest is not None and samples is not None:
            raise ValueError("Pass either sample_manifest or samples, not both.")
        if (
            sample_manifest is None
            and samples is None
            and self.sample_manifest is not None
        ):
            event_samples = pd.Index(self["sample_ID"].dropna().unique())
            omitted = self.sample_manifest.eligible_samples.difference(event_samples)
            if not omitted.empty:
                warnings.warn(
                    f"MAF has an attached sample_manifest with {len(omitted)} "
                    f"eligible sample(s) absent from current events (examples: "
                    f"{omitted[:3].tolist()}); {caller} does not "
                    "implicitly apply it so sliced subsets never resurrect "
                    "excluded samples as wild-type. Pass "
                    "sample_manifest=maf.sample_manifest to retain zero-mutation "
                    "samples for the full cohort, or pass a subsetted manifest.",
                    UserWarning,
                    stacklevel=3,
                )
        sample_universe = None
        if samples is not None:
            sample_universe = pd.Index(pd.unique(pd.Index(list(samples))))
            unknown = pd.Index(self["sample_ID"].unique()).difference(sample_universe)
            if not unknown.empty:
                raise ValueError(
                    f"{len(unknown)} sample(s) with mutation events are missing "
                    f"from samples: {unknown[:5].tolist()}"
                    f"{' ...' if len(unknown) > 5 else ''}. Check that the IDs "
                    "use the same barcode level (aliquot / sample / patient)."
                )

        if "Variant_Classification" in self.columns:
            other_classes = sorted(
                set(self["Variant_Classification"].dropna().astype(str))
                - set(self.nonsynonymous_types)
            )
            # Blank classes are reported by _record_missing_classes instead.
            other_classes = [label for label in other_classes if label.strip()]
            if other_classes:
                warnings.warn(
                    f"{caller} is keeping non-nonsynonymous events "
                    f"{other_classes[:6]}{'...' if len(other_classes) > 6 else ''}. "
                    "For a typical driver-focused oncoplot or frequency analysis, "
                    "call maf.filter_maf(MAF.nonsynonymous_types) first; ignore "
                    "this warning if keeping them is intended.",
                    UserWarning,
                    stacklevel=3,
                )

        if sample_manifest is not None:
            from .SampleManifest import SampleManifest

            if not isinstance(sample_manifest, SampleManifest):
                raise TypeError("sample_manifest must be a SampleManifest.")
            sample_manifest.validate_event_samples(self["sample_ID"])

        events = self
        if "Hugo_Symbol" not in events.columns:
            if events.index.name != "Hugo_Symbol":
                raise ValueError(
                    "MAF must contain 'Hugo_Symbol' as a column or named index."
                )
            gene_symbols = events.index.to_numpy()
            events = self.copy().reset_index(drop=True)
            events["Hugo_Symbol"] = gene_symbols

        blank_gene = events["Hugo_Symbol"].isna()
        if blank_gene.any():
            warnings.warn(
                f"{int(blank_gene.sum())} event(s) with a blank Hugo_Symbol "
                "cannot be placed in a gene row and are left out of the gene "
                "table (their samples are kept).",
                UserWarning,
                stacklevel=3,
            )
        events = _record_missing_classes(events, stacklevel=3)
        return events, sample_universe

    def _finish_gene_table(
        self,
        result,
        events: pd.DataFrame,
        sample_manifest: "SampleManifest | None",
        sample_universe: "pd.Index | None",
        *,
        fill_value: Any,
    ):
        """Apply the sample universe, metadata, scientific context and input
        fingerprint to a freshly built gene × sample ``result``.

        ``fill_value`` is the "no event" cell for samples added here (``False``
        for the string table, ``0`` for encoded counts).
        """
        from .SmallVariationTable import SmallVariationTable

        if sample_universe is not None:
            result = result.reindex(
                columns=sample_universe,
                fill_value=fill_value,
                sample_fill_value=pd.NA,
            )
        elif sample_manifest is None:
            event_samples = pd.Index(self["sample_ID"].dropna().unique())
            lost = event_samples.difference(result.columns)
            if not lost.empty:
                warnings.warn(
                    f"{len(lost)} sample(s) have events but none in a gene "
                    f"row (e.g. {lost[:3].tolist()}); kept as all-False "
                    "columns so frequency denominators stay correct.",
                    UserWarning,
                    stacklevel=3,
                )
                result = result.reindex(
                    columns=result.columns.append(lost),
                    fill_value=fill_value,
                    sample_fill_value=pd.NA,
                )

        if sample_manifest is not None:
            result = result.reindex(
                columns=sample_manifest.eligible_samples,
                fill_value=fill_value,
                sample_fill_value=pd.NA,
            )
            result.sample_metadata = sample_manifest.eligible_frame()

        result.sample_metadata["mutations_count"] = self.mutations_count.reindex(
            result.columns, fill_value=0
        )
        for column, values in self.tmb_by_functional_group.items():
            result.sample_metadata[column] = values.reindex(
                result.columns, fill_value=0
            )

        feature_metadata = events.copy()
        feature_metadata.index = feature_metadata["Hugo_Symbol"]
        present_gene_columns = [
            column
            for column in SmallVariationTable._GENE_LEVEL_COLS
            if column in feature_metadata.columns
        ]
        gene_metadata = feature_metadata[present_gene_columns].groupby(level=0).first()
        aggregated = SmallVariationTable._aggregate_gene_level_metadata(
            feature_metadata
        )
        gene_metadata[aggregated.columns] = aggregated
        result.feature_metadata = gene_metadata.reindex(result.index)

        if sample_manifest is not None:
            result = result.with_scientific_context(sample_manifest=sample_manifest)
        result._validate_metadata()
        self._carry_input_fingerprint(result)
        return result

    def _carry_input_fingerprint(self, table) -> None:
        """Record the source file's checksum on a derived table (``attrs``) so
        statistics computed from it can report their inputs in provenance."""
        from ..provenance import INPUTS_ATTR

        report = self.ingest_report
        if report is not None and report.sha256 is not None:
            table.attrs[INPUTS_ATTR] = [
                {"path": report.path, "bytes": report.bytes, "sha256": report.sha256}
            ]

    def to_pivot_table(
        self,
        sample_manifest: "SampleManifest | None" = None,
        *,
        samples: Iterable[object] | None = None,
    ) -> "SmallVariationTable":
        """Alias for :meth:`to_gene_table` (gene-level pivot table).

        Kept for backward compatibility; ``to_gene_table`` is preferred in new
        code as its name states the granularity.
        """
        return self.to_gene_table(sample_manifest=sample_manifest, samples=samples)

    # Columns to carry into mutation-level feature_metadata
    _FEATURE_META_COLS = [
        # position / structure
        "Hugo_Symbol",
        "Chromosome",
        "Start_Position",
        "End_Position",
        "Strand",
        "EXON",
        "INTRON",
        "cDNA_position",
        "CDS_position",
        "Protein_position",
        # variant identity
        "Variant_Type",
        "Variant_Classification",
        "VARIANT_CLASS",
        "Reference_Allele",
        "Tumor_Seq_Allele2",
        "Consequence",
        "One_Consequence",
        "CONTEXT",
        # functional impact
        "IMPACT",
        "HGVSc",
        "HGVSp_Short",
        "Amino_acids",
        "Codons",
        "SIFT",
        "PolyPhen",
        "DOMAINS",
        # gene-level annotation
        "Entrez_Gene_Id",
        "Gene",
        "BIOTYPE",
        "TRANSCRIPT_STRAND",
        "HGNC_ID",
        "RefSeq",
        "MANE",
        "APPRIS",
        # clinical / databases
        "hotspot",
        "COSMIC",
        "Existing_variation",
        "CLIN_SIG",
        "GENE_PHENO",
        "dbSNP_RS",
        "callers",
    ]

    def to_mutation_table(
        self,
        sample_manifest: "SampleManifest | None" = None,
    ) -> "SmallVariationTable":
        """
        Create a mutation-level pivot table.

        Each row corresponds to a unique mutation (composite index) rather
        than a gene, providing finer resolution than :meth:`to_pivot_table`.
        feature_metadata is populated with per-mutation annotation columns.

        Returns
        -------
        SmallVariationTable
            Pivot table indexed by individual mutations.
        """
        if sample_manifest is None and self.sample_manifest is not None:
            event_samples = pd.Index(self["sample_ID"].dropna().unique())
            omitted = self.sample_manifest.eligible_samples.difference(event_samples)
            if not omitted.empty:
                warnings.warn(
                    f"MAF has an attached sample_manifest with {len(omitted)} "
                    f"eligible sample(s) absent from current events (examples: "
                    f"{omitted[:3].tolist()}); to_mutation_table() does not "
                    "implicitly apply it so sliced subsets never resurrect "
                    "excluded samples as wild-type. Pass "
                    "sample_manifest=maf.sample_manifest to retain zero-mutation "
                    "samples for the full cohort, or pass a subsetted manifest.",
                    UserWarning,
                    stacklevel=2,
                )
        if sample_manifest is not None:
            from .SampleManifest import SampleManifest

            if not isinstance(sample_manifest, SampleManifest):
                raise TypeError("sample_manifest must be a SampleManifest.")
            sample_manifest.validate_event_samples(self["sample_ID"])

        events = _record_missing_classes(self, stacklevel=2)
        numbered = pd.DataFrame(events).copy()
        mutation_index_values = events.index.to_numpy()
        numbered.index = pd.RangeIndex(len(numbered))

        cell_key = pd.DataFrame(
            {
                "_mutation_index": mutation_index_values,
                "sample_ID": numbered["sample_ID"].to_numpy(),
            },
            index=numbered.index,
        )
        dropped_cells = _less_damaging_copies(numbered, cell_key)
        cell_events = numbered.drop(index=dropped_cells)
        mutation_table = cell_events.pivot_table(
            index=events.index.take(cell_events.index),
            columns="sample_ID",
            values="Variant_Classification",
            aggfunc="first",
        ).fillna(False)
        mutation_table = SmallVariationTable(mutation_table)
        if sample_manifest is not None:
            mutation_table = mutation_table.reindex(
                columns=sample_manifest.eligible_samples,
                fill_value=False,
                sample_fill_value=pd.NA,
            )
            mutation_table.sample_metadata = sample_manifest.eligible_frame()

        mutation_table.sample_metadata["mutations_count"] = (
            self.mutations_count.reindex(mutation_table.columns, fill_value=0)
        )
        # Cache the per-functional-group TMB breakdown (the stacked-TMB source a
        # single pivot cell can't reconstruct). Aligns by sample label.
        for col, values in self.tmb_by_functional_group.items():
            mutation_table.sample_metadata[col] = values.reindex(
                mutation_table.columns, fill_value=0
            )

        # Build feature_metadata from MAF rows (one row per unique mutation index)
        metadata_key = pd.DataFrame(
            {"_mutation_index": mutation_index_values},
            index=numbered.index,
        )
        dropped_metadata = _less_damaging_copies(numbered, metadata_key)
        metadata = numbered.drop(index=dropped_metadata).copy()
        metadata.index = events.index.take(metadata.index)
        if (
            self.index.name in self._FEATURE_META_COLS
            and self.index.name not in metadata.columns
        ):
            metadata[self.index.name] = metadata.index.to_numpy()
        present_cols = [c for c in self._FEATURE_META_COLS if c in metadata.columns]
        mutation_table.feature_metadata = metadata[present_cols].reindex(
            mutation_table.index
        )

        if sample_manifest is not None:
            mutation_table = mutation_table.with_scientific_context(
                sample_manifest=sample_manifest
            )

        return mutation_table

    def change_index_level(self, index_col: list[str] | None = None) -> MAF:
        """
        Rebuild the row index from the specified columns.

        Parameters
        ----------
        index_col : list[str] or None, default None
            Columns to concatenate into the index.  When ``None`` the class
            default :attr:`index_col` is used.

        Returns
        -------
        MAF
            A copy of this MAF with the new composite index.
        """
        maf = self.copy()
        if index_col is None:
            index_col = self.index_col
        maf.index = _composite_index(maf, index_col)
        return maf

    @property
    def mutations_count(self) -> pd.Series:
        """
        Count the number of mutations per sample.

        A variant listed in several rows of one sample (annotated to several
        genes or transcripts) counts once, by the identity
        :meth:`calculate_tmb_audit` uses: ``sample_ID``, ``Chromosome``,
        ``Start_Position``, ``Reference_Allele`` and ``Tumor_Seq_Allele2``.
        Rows where one of these is missing cannot be recognised as repeats, so
        each of them counts; so does every row when a whole column is absent.

        Returns
        -------
        pd.Series
            Series indexed by sample ID with mutation counts as values.
        """
        samples = pd.DataFrame(self)[["sample_ID"]]
        return samples[~repeated_variants(self)].groupby("sample_ID").size()

    # Prefix for the per-functional-group mutation-count columns stored in sample_metadata.
    TMB_PREFIX = "tmb_"

    @property
    def counts_by_functional_group(self) -> pd.DataFrame:
        """Per-sample raw mutation counts split by functional group.

        Buckets ``Variant_Classification`` into the six coarse functional groups
        (``core.variant_groups.FUNCTIONAL_GROUP``) and counts raw mutations per
        sample per group (integer counts, *not* per-Mb TMB).

        Variants are counted once, as in :attr:`mutations_count`, so the groups
        of a sample sum to its ``mutations_count``. A variant whose rows
        disagree on the class counts in the group of its most damaging row, as
        ranked in :meth:`calculate_tmb_audit`, whatever the row order.

        Note: counts reflect *this MAF's* events. If the MAF was filtered (e.g.
        nonsynonymous-only) before conversion, the breakdown is of that subset.

        Returns
        -------
        pd.DataFrame
            Indexed by sample ID; columns in ``FUNCTIONAL_ORDER``
            (``Truncating``, ``Splice``, ``Missense``, ``In-frame``, ``Silent``,
            ``Other``), integer counts.
        """
        events = pd.DataFrame(self)[["sample_ID", "Variant_Classification"]]
        events = events[~repeated_variants(self)]
        canonical = _canonical_variant_classifications(events["Variant_Classification"])
        groups = canonical.map(FUNCTIONAL_GROUP).fillna("Other")
        return pd.crosstab(events["sample_ID"], groups).reindex(
            columns=FUNCTIONAL_ORDER, fill_value=0
        )

    @property
    def tmb_by_functional_group(self) -> pd.DataFrame:
        """Per-sample raw mutation counts split by functional group with ``tmb_`` prefix.

        Returns the same per-sample raw mutation counts as
        :attr:`counts_by_functional_group` (integer event counts, **not**
        per-Mb TMB rates), with column names prefixed by :attr:`TMB_PREFIX`
        (``tmb_Truncating``, ``tmb_Splice``, ...) for ``sample_metadata``
        storage and backward compatibility.

        For clean functional-group column names without the ``tmb_`` prefix,
        prefer :attr:`counts_by_functional_group`. For true per-Mb TMB rates
        normalized by callable territory, use :meth:`calculate_tmb_audit`.

        Returns
        -------
        pd.DataFrame
            Indexed by sample ID; columns ``tmb_<group>`` in
            ``FUNCTIONAL_ORDER``, integer mutation counts.
        """
        counts = self.counts_by_functional_group.copy()
        counts.columns = [f"{self.TMB_PREFIX}{g}" for g in counts.columns]
        return counts

    def sort_by_chrom(self) -> MAF:
        """
        Sort rows by genomic coordinates.

        Returns
        -------
        MAF
            MAF sorted by Chromosome, Start_Position, and End_Position.
        """
        chromosome_keys = self["Chromosome"].map(_chromosome_sort_key)
        sortable = self.assign(
            _chromosome_order=chromosome_keys.map(lambda key: key[0]),
            _chromosome_label=chromosome_keys.map(lambda key: key[1]),
        )
        return sortable.sort_values(
            by=[
                "_chromosome_order",
                "_chromosome_label",
                "Start_Position",
                "End_Position",
            ],
            kind="stable",
        ).drop(columns=["_chromosome_order", "_chromosome_label"])

    @staticmethod
    def merge_mafs(mafs: list[MAF], *, allow_mixed_builds: bool = False) -> MAF:
        """
        Concatenate multiple MAF objects into one.

        Merging files from different sources (e.g. GDC GRCh38 with cBioPortal
        GRCh37) silently puts two coordinate systems in one table, so mixed
        ``NCBI_Build`` values or mixed ``chr1``/``1`` naming raise unless
        explicitly allowed.

        Parameters
        ----------
        mafs : list[MAF]
            MAF objects to concatenate.
        allow_mixed_builds : bool, default False
            Skip the genome-build and chromosome-naming consistency check.

        Returns
        -------
        MAF
            A single MAF containing all rows from the input MAFs.

        Raises
        ------
        ValueError
            If the inputs mix genome builds or chromosome naming styles and
            ``allow_mixed_builds`` is False.
        """
        merged = MAF(pd.concat(mafs))
        if not allow_mixed_builds:
            problems = []
            if "NCBI_Build" in merged.columns:
                builds = sorted(merged["NCBI_Build"].dropna().astype(str).unique())
                if len(builds) > 1:
                    problems.append(f"genome builds {builds}")
            if "Chromosome" in merged.columns:
                styles = sorted(
                    {
                        maf_io.chromosome_style(value)
                        for value in merged["Chromosome"].dropna()
                    }
                )
                if len(styles) > 1:
                    problems.append("chromosome naming 'chr1' and '1'")
            if problems:
                raise ValueError(
                    "merge_mafs inputs mix " + " and ".join(problems) + ". "
                    "Lift over / harmonize the inputs first, or pass "
                    "allow_mixed_builds=True if this is intended."
                )
        return merged

    @classmethod
    def read_csv(
        cls,
        csv_path: str | os.PathLike,
        sep: str = "\t",
        reindex: bool = False,
        sample_col: str | None = None,
    ) -> MAF:
        """
        Read a CSV/TSV file into a MAF object.

        Parameters
        ----------
        csv_path : str or os.PathLike
            Path to the CSV or TSV file.
        sep : str, default "\\t"
            Column delimiter.
        reindex : bool, default False
            If ``True``, rebuild the composite index from :attr:`index_col`
            after reading.  Otherwise the first column is used as the index.
            When that column is ``Hugo_Symbol``, it is preserved as an event
            column instead because gene symbols are not unique mutation IDs.
        sample_col : str or None, default None
            Source column to copy into the canonical ``sample_ID`` column.
            Leave as ``None`` when the input already contains ``sample_ID``.

        Returns
        -------
        MAF
            MAF constructed from the file contents.

        Raises
        ------
        ValueError
            If ``sample_col`` is provided but is absent from the input.
        """
        if reindex:
            maf = cls(pd.read_csv(csv_path, sep=sep))
            maf = maf.change_index_level()
        else:
            maf = cls(pd.read_csv(csv_path, sep=sep, index_col=0))
            if maf.index.name == "Hugo_Symbol":
                maf = cls(maf.reset_index())

        if sample_col is not None:
            if sample_col not in maf.columns:
                raise ValueError(
                    f"MAF is missing requested sample column '{sample_col}'."
                )
            maf["sample_ID"] = maf[sample_col]
        return maf

    def to_csv(self, csv_path: str | os.PathLike, **kwargs: Any) -> None:
        """
        Write the MAF to a CSV/TSV file.

        Default behaviour writes a tab-separated file with the index included.

        Parameters
        ----------
        csv_path : str or os.PathLike
            Destination file path.
        **kwargs : Any
            Additional keyword arguments forwarded to
            ``pd.DataFrame.to_csv``.
        """
        # Set default arguments
        kwargs.setdefault("index", True)  # Ensure index is saved by default
        kwargs.setdefault("sep", "\t")  # Default to tab-separated values

        # Call the parent class's to_csv method
        super().to_csv(csv_path, **kwargs)

    def to_maf(self, maf_path: str | os.PathLike, **kwargs: Any) -> None:
        """
        Write the data as a standard MAF file (tab-separated, no index column).

        This is the canonical MAF writer; ``to_MAF`` and ``write_maf`` are
        deprecated aliases kept for backward compatibility.

        Parameters
        ----------
        maf_path : str or os.PathLike
            Destination file path.
        **kwargs : Any
            Additional keyword arguments forwarded to
            ``pd.DataFrame.to_csv``.
        """
        # Set default arguments
        kwargs.setdefault("index", False)  # MAF files have no index column
        kwargs.setdefault("sep", "\t")  # Default to tab-separated values

        # Call the parent class's to_csv method
        super().to_csv(maf_path, **kwargs)

    def to_MAF(self, maf_path: str | os.PathLike, **kwargs: Any) -> None:
        """Deprecated alias for :meth:`to_maf`."""
        warn_deprecated("MAF.to_MAF()", "MAF.to_maf()")
        self.to_maf(maf_path, **kwargs)

    def to_base_change_pivot_table(self) -> PivotTable:
        """
        Build a base-change pivot table with transition/transversion stats.

        Only SNPs are considered, and a variant annotated to several genes
        counts once per sample.  The returned PivotTable has base-change
        categories as rows and samples as columns, with ``ti``, ``tv``, and
        ``ti/tv`` ratio stored in ``sample_metadata``.

        Returns
        -------
        PivotTable
            Pivot table of base-change counts with ti/tv metadata.
        """
        maf = self.copy()
        snp = maf.loc[maf.Variant_Type == "SNP"]
        base_change = snp.loc[
            ~repeated_variants(snp),
            ["Reference_Allele", "Tumor_Seq_Allele2", "sample_ID"],
        ]
        base_change["Base_Change"] = (
            base_change["Reference_Allele"] + "→" + base_change["Tumor_Seq_Allele2"]
        )
        canonical_base_changes = [
            "A→G",
            "C→T",
            "G→A",
            "T→C",
            "A→C",
            "A→T",
            "C→A",
            "C→G",
            "G→C",
            "G→T",
            "T→A",
            "T→G",
        ]
        sample_ids = pd.Index(maf["sample_ID"].dropna().unique())
        pivot_table = base_change.pivot_table(
            values="Reference_Allele",
            index="sample_ID",
            columns="Base_Change",
            aggfunc="count",
            fill_value=0,
        )
        pivot_table = pivot_table.reindex(
            index=sample_ids,
            columns=canonical_base_changes,
            fill_value=0,
        ).fillna(0)
        pivot_table = PivotTable(pivot_table.T)
        pivot_table.sample_metadata["ti"] = pivot_table.loc[
            ["A→G", "C→T", "G→A", "T→C"]
        ].sum()
        pivot_table.sample_metadata["tv"] = pivot_table.loc[
            ["A→C", "A→T", "C→A", "C→G", "G→C", "G→T", "T→A", "T→G"]
        ].sum()
        transversions = pivot_table.sample_metadata.tv
        pivot_table.sample_metadata["ti/tv"] = pivot_table.sample_metadata.ti.div(
            transversions.where(transversions.ne(0))
        )
        return pivot_table

    def get_protein_info(
        self, gene: str, transcript: str | None = None
    ) -> tuple[int | None, list[dict]]:
        """
        Extract protein mutation information for a given gene.

        Amino-acid positions are only comparable within one transcript, so
        exactly one is used: ``transcript`` when given, else the only one the
        gene is annotated on, else the only one with ``CANONICAL == "YES"``.
        A warning gives the number of mutations left out by a choice made
        without ``transcript``. Transcript IDs come from
        ``Transcript_ID``, ``Annotation_Transcript`` or ``RefSeq``, the first
        that is filled in for the gene.

        Parameters
        ----------
        gene : str
            Hugo gene symbol to query.
        transcript : str, optional
            Transcript to use, e.g. ``"ENST00000320301"``. Without a version it
            matches every version in the MAF.

        Returns
        -------
        AA_length : int or None
            Total amino-acid length of the protein, or ``None`` if
            unavailable.
        mutations_data : list[dict]
            List of dicts with keys ``"position"``, ``"type"``, and
            ``"count"`` describing nonsynonymous mutations. When the MAF has
            a protein change for them, ``"HGVSp_Short"`` holds the most
            frequent one (the first alphabetically on a tie); otherwise the
            key is absent. ``"count"`` covers every change at that position
            and type, not only the one named.

        Raises
        ------
        ValueError
            If the gene is on several transcripts and none can be chosen, if
            ``transcript`` is not among them, if the chosen rows disagree on
            the protein length, or if the MAF has no amino-acid positions.
        """
        AA_length, mutations_data, _, _ = self._protein_info(gene, transcript)
        return AA_length, mutations_data

    def _protein_info(
        self, gene: str, transcript: str | None
    ) -> tuple[int | None, list[dict], str | None, dict[str, int]]:
        """:meth:`get_protein_info` plus the ID of the transcript used and the
        mutations left out by that choice (see :func:`_select_transcript`)."""
        maf = self.filter_maf(self.nonsynonymous_types)
        gene_rows = pd.DataFrame(maf.loc[maf["Hugo_Symbol"] == gene])
        gene_rows = gene_rows.reset_index(drop=True)

        # Position source, best first: VEP/GDC/cBioPortal Protein_position,
        # then HGVSp_Short (vcf2maf/cBioPortal), then Protein_Change
        # (Funcotator/Oncotator/legacy TCGA).
        if "Protein_position" in gene_rows.columns:
            positions = gene_rows["Protein_position"].map(maf_io.protein_start)
            if positions.isna().all():
                positions = None
        else:
            positions = None
        if positions is None:
            for column in ("HGVSp_Short", "Protein_Change"):
                if column in gene_rows.columns:
                    positions = gene_rows[column].map(maf_io.hgvsp_start)
                    break
        if positions is None:
            raise ValueError(
                "Lollipop needs amino-acid positions: the MAF has none of "
                "Protein_position, HGVSp_Short or Protein_Change."
            )

        # Total AA length from "858/1210" -> 1210. cBioPortal stores bare
        # positions, so the length may be unknown (None).
        lengths = None
        if "Protein_position" in gene_rows.columns:
            lengths = gene_rows["Protein_position"].map(maf_io.protein_length)
        protein_changes = None
        if "HGVSp_Short" in gene_rows.columns:
            changes = gene_rows["HGVSp_Short"]
            # Blanks and placeholders ("", ".", "p.?") carry no position.
            protein_changes = changes.where(
                changes.map(maf_io.hgvsp_start).notna()
            ).astype(object)
        canonical = False
        if "CANONICAL" in gene_rows.columns:
            canonical = gene_rows["CANONICAL"].eq("YES")
        mutations = pd.DataFrame(
            {
                "position": pd.to_numeric(positions, errors="coerce"),
                "type": gene_rows["Variant_Classification"],
                "length": pd.to_numeric(lengths, errors="coerce"),
                "transcript_id": maf_io.transcript_ids(gene_rows),
                "canonical": canonical,
                "HGVSp_Short": protein_changes,
            },
            index=gene_rows.index,
        )
        mutations, transcript, left_out = _select_transcript(
            mutations, gene, transcript
        )

        length_counts = mutations["length"].dropna().astype(int).value_counts()
        if len(length_counts) > 1:
            by_count = sorted(length_counts.items(), key=lambda item: (-item[1], item))
            on_transcript = f" on transcript {transcript}" if transcript else ""
            argument = f", transcript={transcript!r}" if transcript else ""
            raise ValueError(
                f"{gene} has mutations{on_transcript} with different protein lengths ("
                + ", ".join(
                    f"{size} aa: {count} mutation(s)" for size, count in by_count
                )
                + "), whose amino-acid positions cannot be combined. Keep one length, "
                f"e.g. maf[maf['Protein_position'].str.endswith('/{by_count[0][0]}', "
                f"na=False)].plot.lollipop({gene!r}{argument})"
                + ("." if transcript else ", or add a Transcript_ID column.")
            )
        AA_length = int(length_counts.index[0]) if len(length_counts) else None

        # count mutations and to dict
        mutations_data = []
        placed = mutations.dropna(subset=["position", "type"]).astype({"position": int})
        for (position, mutation_type), rows in placed.groupby(["position", "type"]):
            entry = {"position": position, "type": mutation_type, "count": len(rows)}
            most_frequent = rows["HGVSp_Short"].dropna().mode()  # sorted
            if len(most_frequent):
                entry["HGVSp_Short"] = most_frequent.iloc[0]
            mutations_data.append(entry)

        return AA_length, mutations_data, transcript, left_out

    @staticmethod
    def infer_protein_length(
        gene: str,
        max_position: int,
        protein_domains_path: str | os.PathLike | None = None,
    ) -> int | None:
        """Pick a protein length for ``gene`` from the domain table.

        Used when the MAF stores bare amino-acid positions (cBioPortal) and so
        carries no ``pos/length``. The first listed transcript long enough to
        contain ``max_position`` is chosen, with a warning naming it.
        Returns ``None`` when no transcript fits.
        """
        if protein_domains_path is None:
            protein_domains_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "../data/protein_domains.csv",
            )
        domains = pd.read_csv(protein_domains_path, index_col=0, low_memory=False)
        lengths = (
            domains.loc[domains["HGNC"] == gene, ["refseq.ID", "aa.length"]]
            .drop_duplicates()
            .loc[lambda frame: frame["aa.length"] >= max_position]
        )
        if lengths.empty:
            return None
        chosen = lengths.iloc[0]
        warnings.warn(
            f"The MAF has no protein length for {gene}; using "
            f"{int(chosen['aa.length'])} aa from {chosen['refseq.ID']} "
            "(domain table). Positions may refer to another transcript.",
            UserWarning,
            stacklevel=2,
        )
        return int(chosen["aa.length"])

    @staticmethod
    def get_domain_info(
        gene_name: str,
        AA_length: int,
        protein_domains_path: str | os.PathLike | None = None,
        drop_provisional_superfamilies: bool = True,
    ) -> tuple[list[dict], str]:
        """
        Look up protein domain annotations for a gene.

        Parameters
        ----------
        gene_name : str
            HGNC gene symbol.
        AA_length : int
            Amino-acid length used to match the correct transcript.
        protein_domains_path : str, os.PathLike, or None, default None
            Path to a protein domains CSV.  When ``None`` the bundled
            dataset (derived from maftools) is used.
        drop_provisional_superfamilies : bool, default True
            Drop NCBI "Provisional" models that overlap another domain, e.g.
            ``PHA03098``, which covers 80% of KEAP1. They are kept where they
            are the only annotation.

        Returns
        -------
        domains : list[dict]
            List of dicts with ``"Start"``, ``"End"``, and ``"Label"`` keys.
        refseq_id : str
            The RefSeq transcript ID used.

        Raises
        ------
        ValueError
            If no domain information is found for the given gene and length.
        """
        if protein_domains_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # get domain info from https://github.com/PoisonAlien/maftools/blob/master/inst/extdata/protein_domains.RDs
            protein_domains_path = os.path.join(
                script_dir, "../data/protein_domains.csv"
            )

        protein_domains = pd.read_csv(
            protein_domains_path, index_col=0, low_memory=False
        )
        subset = protein_domains.loc[
            (protein_domains.HGNC == gene_name)
            & (protein_domains["aa.length"] == AA_length)
        ]
        if subset.empty:
            raise ValueError(
                f"No domain info found for {gene_name} with length {AA_length}"
            )

        refseq_ids = subset["refseq.ID"].unique()
        if len(refseq_ids) != 1:
            warnings.warn(
                f"Multiple refseq.IDs found for {gene_name} with length {AA_length}: {refseq_ids}. "
                f"Selecting the first one: {refseq_ids[0]}"
            )
            subset = subset[subset["refseq.ID"] == refseq_ids[0]]
        if drop_provisional_superfamilies:
            subset = _drop_provisional_superfamilies(subset)
        return subset[["Start", "End", "Label"]].to_dict(orient="records"), refseq_ids[
            0
        ]

    def write_maf(self, file_path: str | os.PathLike) -> None:
        """Deprecated alias for :meth:`to_maf`."""
        warn_deprecated("MAF.write_maf()", "MAF.to_maf()")
        self.to_maf(file_path)

    def write_SigProfilerMatrixGenerator_format(
        self, output_path: str | os.PathLike
    ) -> None:
        """Deprecated alias for :meth:`to_sigprofiler`."""
        warn_deprecated(
            "MAF.write_SigProfilerMatrixGenerator_format()", "MAF.to_sigprofiler()"
        )
        self.to_sigprofiler(output_path)

    def to_sigprofiler(self, output_path: str | os.PathLike) -> None:
        """
        Convert and write the MAF in SigProfilerMatrixGenerator format.

        Renames columns to match the SigProfilerMatrixGenerator standard and
        filters to rows whose ``Variant_Type`` is SNP, INS, or DEL. A variant
        annotated to several genes is written once per sample, so mutation
        matrices built from the file count it once.

        Parameters
        ----------
        output_path : str or os.PathLike
            Destination TSV file path.
        """
        rename_dict = {
            "sample_ID": "Sample",
            "Chromosome": "chrom",
            "Start_Position": "pos_start",
            "End_Position": "pos_end",
            "Reference_Allele": "ref",
            "Tumor_Seq_Allele2": "alt",
            "Variant_Type": "mut_type",
        }
        maf = self[self["Variant_Type"].isin(["SNP", "INS", "DEL"])].copy()
        maf = maf[~repeated_variants(maf)]
        maf = maf.rename(columns=rename_dict)
        maf.to_csv(output_path, sep="\t", index=False)

    def select_samples(self, sample_IDs: list[str]) -> MAF:
        """
        Select rows belonging to specific samples.

        Parameters
        ----------
        sample_IDs : list[str]
            Sample identifiers to keep.

        Returns
        -------
        MAF
            A copy containing only rows for the requested samples.
        """
        return self[self.sample_ID.isin(sample_IDs)].copy()

    def summary_stats(
        self, samples: "Iterable[object] | SampleManifest | None" = None
    ) -> dict[str, Any]:
        """Return cohort-level summary statistics for this MAF.

        Computes sample count, mutated gene count, variant count, median
        variants per sample, missense fraction, and (when columns permit)
        SNV fraction and Ti/Tv ratio on the current MAF. A variant annotated to
        several genes counts once per sample, as in :attr:`mutations_count`.

        Parameters
        ----------
        samples : iterable or SampleManifest, optional
            Every profiled sample, including those without mutations. They
            count in ``samples`` and, as zero, in ``median_per_sample``.
            Without it only samples that have rows in this MAF count.

        Returns
        -------
        dict[str, Any]
            Plain dictionary of cohort-level summary numbers.
        """
        from ..plot.wes import summary_stats

        return summary_stats(self, samples=samples)

    def detect_kataegis(
        self,
        *,
        sample: str | None = None,
        min_mutations: int = 6,
        max_mean_distance: float = 1000.0,
        snv_only: bool = True,
    ) -> pd.DataFrame:
        """Detect localized hypermutation (kataegis) clusters in this MAF.

        Parameters
        ----------
        sample : str, optional
            Restrict detection to a single sample; ``None`` evaluates every
            sample in the MAF.
        min_mutations : int, default 6
            Minimum consecutive variants required to call a cluster.
        max_mean_distance : float, default 1000.0
            Maximum mean inter-mutation distance in base pairs.
        snv_only : bool, default True
            Restrict to SNPs (``Variant_Type == "SNP"``).

        Returns
        -------
        pd.DataFrame
            Kataegis cluster table with provenance attached in ``attrs``.
        """
        from ..plot.wes import detect_kataegis

        return detect_kataegis(
            self,
            sample=sample,
            min_mutations=min_mutations,
            max_mean_distance=max_mean_distance,
            snv_only=snv_only,
        )

    def compare_cohorts(
        self,
        other: MAF,
        cohort1_name: str | None = None,
        cohort2_name: str | None = None,
        min_mutated: int = 1,
        *,
        cohort1_samples: "Iterable[object] | SampleManifest | None" = None,
        cohort2_samples: "Iterable[object] | SampleManifest | None" = None,
        name1: str | None = None,
        name2: str | None = None,
    ) -> pd.DataFrame:
        """Compare per-gene mutation frequencies against another MAF cohort.

        Parameters
        ----------
        other : MAF
            Comparison cohort MAF.
        cohort1_name : str, optional
            Label prefix for this cohort's count and frequency columns
            (defaults to ``"Cohort1"``).
        cohort2_name : str, optional
            Label prefix for ``other`` cohort's count and frequency columns
            (defaults to ``"Cohort2"``).
        min_mutated : int, default 1
            Minimum mutated samples in at least one cohort to include a gene.
        cohort1_samples, cohort2_samples : iterable or SampleManifest, optional
            Every profiled sample of this cohort and of ``other``, including
            samples without mutations. A manifest contributes its eligible
            samples. A MAF has no rows for samples without mutations, so
            without these arguments the denominators are too small and a
            ``UserWarning`` is raised.
        name1, name2 : str, optional
            Backward-compatible aliases for ``cohort1_name`` and ``cohort2_name``.

        Returns
        -------
        pd.DataFrame
            Per-gene counts, denominators (``{cohort}_denominator``),
            frequencies, odds ratio with its 95% confidence interval
            (``ci_low``, ``ci_high``), Fisher exact p-value and
            Benjamini-Hochberg adjusted p-value.

        Raises
        ------
        ValueError
            If a sample with mutation events is missing from its cohort's
            sample list.

        Examples
        --------
        >>> result = luad.compare_cohorts(
        ...     lusc,
        ...     cohort1_name="LUAD",
        ...     cohort2_name="LUSC",
        ...     cohort1_samples=all_luad_ids,
        ...     cohort2_samples=all_lusc_ids,
        ... )
        >>> luad.plot.forest(result)
        """
        from ..plot.wes import compare_cohorts

        return compare_cohorts(
            self,
            other,
            cohort1_name=cohort1_name,
            cohort2_name=cohort2_name,
            min_mutated=min_mutated,
            cohort1_samples=cohort1_samples,
            cohort2_samples=cohort2_samples,
            name1=name1,
            name2=name2,
        )
