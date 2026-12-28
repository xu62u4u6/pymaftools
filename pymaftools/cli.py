"""Small command-line interface for agents and shell pipelines.

``pymaftools <command> --help`` documents each command. Every command can emit
JSON (``--json``) that carries the same provenance as the Python API, so an
MCP server or agent can wrap these commands without parsing prose::

    pymaftools inspect cohort.maf --json
    pymaftools oncoplot cohort.maf -o oncoplot.png --top 20
    pymaftools interactions cohort.maf --top 25 --json
    pymaftools session-info

Every JSON record starts with ``schema_version`` (see
:data:`pymaftools.provenance.SCHEMA_VERSION`) and ``pymaftools_version``;
``pymaftools --version`` prints the installed version.

Exit codes: 0 success; 1 error (message on stderr, or a JSON ``error`` object
with ``--json``); 2 input rejected by ``--validate strict``.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_INPUT = 2


_CLI_WORDING = [
    (re.compile(pattern, re.DOTALL), replacement)
    for pattern, replacement in (
        (
            r"To merge each patient's samples first, add analysis_unit=.*$",
            "To merge each patient's samples first, pass --analysis-unit patient.",
        ),
        (
            r"consider stratifying by TMB or excluding hypermutators before "
            r"interpreting individual pairs, e\.g\. table\.somatic_interactions\(.*$",
            "consider excluding hypermutators before interpreting individual pairs.",
        ),
        (r"Pass e\.g\. top=(\d+)", r"Pass e.g. --top \1"),
        (r"Pass e\.g\. alpha=([\d.]+)", r"Pass e.g. --alpha \1"),
        (
            r"call maf\.filter_maf\(MAF\.nonsynonymous_types\) first",
            "leave out --all-classes",
        ),
        (
            r"; pass render\(show_sample_labels=True\) to force them",
            "; plots of fewer samples show them",
        ),
        (r"raise figsize/dpi", "raise --width or --dpi"),
        (r"pass validate='warn'", "pass --validate warn"),
        (
            r"\(see the error's \.report for the full ingest report\)",
            "(--json prints the full ingest report)",
        ),
        (r"Pass deduplicate=True to drop them", "Drop them from the file first"),
        (
            r"pass sample_ID=\.\.\. so files",
            "write the real sample IDs into that column so files",
        ),
    )
]
"""Python-API advice in library messages, and what a CLI user can do instead."""


def _cli_wording(message: str) -> str:
    """Rewrite Python-API advice in ``message`` as the matching CLI flag."""
    for pattern, replacement in _CLI_WORDING:
        message = pattern.sub(replacement, message)
    return message


def _read_maf(path: str, validate: str, all_classes: bool):
    from .core.MAF import MAF

    maf = MAF.read_maf(path, validate=validate)
    if not all_classes:
        maf = maf.filter_maf(MAF.nonsynonymous_types)
    return maf


_SAMPLE_COLUMN_NAMES = (
    "SAMPLE_ID",
    "sample_ID",
    "sample_id",
    "Sample Identifier",
    "Tumor_Sample_Barcode",
    "sample",
)
"""Header names recognised as the sample-ID column of a ``--samples`` table."""

_PATIENT_COLUMN_NAMES = (
    "PATIENT_ID",
    "patient_ID",
    "patient_id",
    "Patient Identifier",
    "patient",
)
"""Header names recognised as the patient-ID column of a ``--samples`` table."""


def _read_sample_table(
    path: str,
    sample_col: str | None = None,
    patient_col: str | None = None,
) -> tuple[list[str], list[str] | None, str | None]:
    """Read sample IDs (and optional patient IDs) from a ``--samples`` file.

    Returns ``(samples, patient_ids, resolved_patient_col)``.
    """
    import csv

    with open(path, newline="", encoding="utf-8-sig") as handle:
        lines = [line for line in handle if line.strip() and not line.startswith("#")]
    if not lines:
        raise ValueError(f"--samples file {path!r} lists no sample IDs.")
    delimiter = "\t" if "\t" in lines[0] else ("," if "," in lines[0] else None)
    rows = (
        [row for row in csv.reader(lines, delimiter=delimiter)]
        if delimiter
        else [[line.strip()] for line in lines]
    )
    header = [name.strip() for name in rows[0]]
    has_header = False
    if sample_col is not None:
        if sample_col not in header:
            raise ValueError(
                f"--sample-col {sample_col!r} not in the header of {path!r}: "
                f"{header[:20]}"
            )
        sample_idx = header.index(sample_col)
        has_header = True
    else:
        sample_idx = next(
            (header.index(name) for name in _SAMPLE_COLUMN_NAMES if name in header),
            None,
        )
        if sample_idx is not None:
            has_header = True
        else:
            sample_idx = 0

    if patient_col is not None:
        if not delimiter:
            raise ValueError(
                f"--patient-col {patient_col!r} requires a tab- or comma-separated "
                f"table with a header; {path!r} appears to be a plain ID list."
            )
        if patient_col not in header:
            raise ValueError(
                f"--patient-col {patient_col!r} not in the header of {path!r}: "
                f"{header[:20]}"
            )
        patient_idx = header.index(patient_col)
        resolved_patient_col: str | None = patient_col
        has_header = True
    elif has_header:
        patient_idx = next(
            (header.index(name) for name in _PATIENT_COLUMN_NAMES if name in header),
            None,
        )
        resolved_patient_col = header[patient_idx] if patient_idx is not None else None
    else:
        patient_idx = None
        resolved_patient_col = None

    data_rows = rows[1:] if has_header else rows
    samples: list[str] = []
    patient_ids: list[str] | None = [] if patient_idx is not None else None
    for row in data_rows:
        sample_id = row[sample_idx].strip() if len(row) > sample_idx else ""
        if not sample_id:
            continue
        samples.append(sample_id)
        if patient_ids is not None and patient_idx is not None:
            patient_ids.append(
                row[patient_idx].strip() if len(row) > patient_idx else ""
            )
    if len(set(samples)) != len(samples):
        raise ValueError(f"--samples file {path!r} contains duplicate sample IDs.")
    return samples, patient_ids, resolved_patient_col


def read_sample_list(path: str, sample_col: str | None = None) -> list[str]:
    """Read the full sample universe for ``--samples``.

    Accepts a plain list (one ID per line) or a tab/comma-separated table such
    as a cBioPortal ``data_clinical_sample.txt``. ``#`` lines are skipped. In a
    table the ID column is ``sample_col``, or the first header matching
    :data:`_SAMPLE_COLUMN_NAMES`; otherwise the first field of each line.
    """
    samples, _, _ = _read_sample_table(path, sample_col=sample_col)
    return samples


def _gene_table(maf, args):
    """Gene x sample table over the declared universe (``--samples``) if any."""
    samples_path = getattr(args, "samples", None)
    if samples_path:
        patient_col = getattr(args, "patient_col", None)
        samples, patient_ids, resolved_patient_col = _read_sample_table(
            samples_path,
            sample_col=getattr(args, "sample_col", None),
            patient_col=patient_col,
        )
        if patient_ids is not None:
            missing = [
                sample for sample, patient in zip(samples, patient_ids) if not patient
            ]
            if missing:
                if (
                    patient_col is not None
                    or getattr(args, "analysis_unit", "sample") == "patient"
                ):
                    raise ValueError(
                        f"--samples file {samples_path!r} is missing patient IDs in "
                        f"column {resolved_patient_col!r} for {len(missing)} sample(s) "
                        f"(e.g. {missing[:5]}). Fill in those patient IDs or specify "
                        "another column with --patient-col NAME."
                    )
                warnings.warn(
                    f"--samples column {resolved_patient_col!r} is missing values for "
                    f"{len(missing)} sample(s) (e.g. {missing[:5]}); patient IDs were "
                    "not attached. Pass --patient-col NAME with a complete column "
                    "to use --analysis-unit patient.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                import pandas as pd

                from .core.SampleManifest import SampleManifest

                manifest = SampleManifest(
                    pd.DataFrame(
                        {"patient_id": patient_ids, "eligible": True},
                        index=samples,
                    )
                )
                return maf.to_gene_table(sample_manifest=manifest)
        return maf.to_gene_table(samples=samples)
    warnings.warn(
        "No --samples given: the sample universe is only the samples with at least "
        "one event in this MAF, so sequenced samples without mutations are missing "
        "from every frequency and test denominator. Pass --samples <file> with "
        "the full list of sequenced samples.",
        UserWarning,
        stacklevel=2,
    )
    return maf.to_gene_table()


def _cli_parameters(args, **extra) -> dict[str, Any]:
    """Parameters common to every analysis command, for provenance."""
    record = {
        "validate": args.validate,
        "all_classes": getattr(args, "all_classes", False),
        "samples_file": getattr(args, "samples", None),
    }
    record.update(extra)
    return record


def _top_genes(table, top: int) -> list[dict[str, Any]]:
    # Same ranking as the oncoplot command (add_freq + sort_features), so the
    # two commands list tied genes in the same order.
    ranked = table.add_freq().sort_features(by="freq").head(top)
    binary = ranked.to_binary_table()
    n_samples = table.shape[1]
    return (
        [
            {
                "gene": str(gene),
                "mutated_samples": int(binary.loc[gene].sum()),
                "fraction": float(ranked.feature_metadata.loc[gene, "freq"]),
            }
            for gene in ranked.index
        ]
        if n_samples
        else []
    )


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    from .core.MAF import MAF, repeated_variants
    from .core.maf_io import label_missing_classes
    from .provenance import session_info

    full = MAF.read_maf(args.maf, validate=args.validate)
    report = full.ingest_report
    variants = full[~repeated_variants(full)]
    classes = label_missing_classes(variants["Variant_Classification"]).value_counts()
    nonsynonymous = full.filter_maf(MAF.nonsynonymous_types)
    table = _gene_table(nonsynonymous, args)
    # None means "unknown": no --samples table with complete patient IDs.
    manifest = table.sample_manifest
    samples_per_patient = None if manifest is None else manifest.patient_counts
    return {
        "command": "inspect",
        "ingest_report": report.to_dict() if report is not None else None,
        "n_events": int(len(variants)),
        "n_samples_with_events": int(full["sample_ID"].nunique()),
        "n_samples": int(table.shape[1]),
        "sample_universe_source": "samples_file" if args.samples else "maf_events",
        "n_patients": (
            None if samples_per_patient is None else int(len(samples_per_patient))
        ),
        "n_multi_sample_patients": (
            None
            if samples_per_patient is None
            else int((samples_per_patient > 1).sum())
        ),
        "n_genes": int(full["Hugo_Symbol"].nunique()),
        "n_nonsynonymous_events": int((~repeated_variants(nonsynonymous)).sum()),
        "variant_classification_counts": {
            str(name): int(count) for name, count in classes.items()
        },
        "top_genes_nonsynonymous": _top_genes(table, args.top),
        "session": session_info(),
    }


def _single_class_bar_options(maf, table, class_cmap: dict) -> dict[str, Any]:
    """``add_bar`` options that key the count bars to the matrix legend.

    When every event has the same class, the bars' own legend ("Missense") only
    repeats the matrix legend ("Missense_Mutation"), so the bars take the matrix
    colour and drop theirs. Empty when the bars need their own legend.
    """
    from .core.maf_io import label_missing_classes
    from .core.variant_groups import FUNCTIONAL_GROUP

    classes = label_missing_classes(maf["Variant_Classification"]).unique()
    if len(classes) != 1 or classes[0] not in class_cmap:
        return {}
    (only_class,) = classes
    if not table.eq(only_class).to_numpy().any():  # e.g. only Multi_Hit is drawn
        return {}
    group = FUNCTIONAL_GROUP.get(only_class, "Other")
    return {"cmap": {group: class_cmap[only_class]}, "show_legend": False}


def cmd_oncoplot(args: argparse.Namespace) -> dict[str, Any]:
    from .plot.summary import write_figure_summary
    from .provenance import Provenance, table_inputs, table_sample_universe

    maf = _read_maf(args.maf, args.validate, args.all_classes)
    table = _gene_table(maf, args)
    if table.shape[0] == 0:
        raise ValueError(
            "No genes left to plot after filtering"
            + ("" if args.all_classes else " to nonsynonymous variant classes")
            + "; pass --all-classes to keep every classification."
        )
    table = table.add_freq().sort_features(by="freq").head(args.top)
    # Waterfall order: samples sorted by the mutation pattern of the plotted genes.
    table = table.sort_samples_by_mutations(top=table.shape[0])
    oncoplot = table.plot.oncoplot(figsize=(args.width, args.height)).main()
    bar_options = _single_class_bar_options(maf, table, oncoplot.cmap)
    oncoplot = (
        oncoplot.add_freq()
        .add_bar("mutations_count", side="top", **bar_options)
        .render()
    )
    oncoplot.save(args.output, dpi=args.dpi)
    record = oncoplot.summary(dpi=args.dpi)
    record["warnings"] = [_cli_wording(message) for message in record["warnings"]]
    record["samples_sorted_by"] = "sort_samples_by_mutations (plotted genes, waterfall)"
    if not args.samples:
        record["warnings"].append(
            "sample universe = samples with events in the MAF (no --samples): "
            "frequencies omit sequenced samples without mutations"
        )
    record["provenance"] = Provenance(
        analysis="cli.oncoplot",
        parameters=_cli_parameters(
            args,
            top=args.top,
            figsize=[args.width, args.height],
            dpi=args.dpi,
        ),
        inputs=table_inputs(table),
        sample_universe=table_sample_universe(table),
    ).to_dict()
    sidecar = write_figure_summary(record, args.output, figure_path=args.output)
    oncoplot.close()
    record["command"] = "oncoplot"
    record["summary_path"] = str(sidecar)
    return record


def cmd_interactions(args: argparse.Namespace) -> dict[str, Any]:
    from .plot.wes import somatic_interactions
    from .provenance import PROVENANCE_ATTR, dataframe_to_dict

    maf = _read_maf(args.maf, args.validate, args.all_classes)
    table = _gene_table(maf, args)
    if (
        args.analysis_unit == "patient"
        and table.sample_manifest is None
        and "patient_id" not in table.sample_metadata.columns
    ):
        raise ValueError(
            "--analysis-unit patient requires patient IDs, but none were found. "
            "Pass --samples <file> pointing to a tab- or comma-separated table with "
            f"a patient-ID column ({', '.join(_PATIENT_COLUMN_NAMES[:3])}, ...), "
            "or name it explicitly with --patient-col NAME."
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = somatic_interactions(
            table,
            top=args.top,
            alpha=args.alpha,
            analysis_unit=args.analysis_unit,
        )
    for caught_warning in caught:
        message = str(caught_warning.message)
        if "several samples in this table" in message:
            message = _cli_wording(message)
            if table.sample_manifest is None:
                message += (
                    " This needs --samples <clinical.tsv> with a patient-ID column "
                    "(or --patient-col NAME)."
                )
        warnings.warn(message, caught_warning.category, stacklevel=2)
    # Tied FDR values are common; order them by the raw p-value.
    stats = stats.sort_values(["adjusted_p_value", "p_value"], na_position="last")
    extra_params: dict[str, Any] = {"analysis_unit": args.analysis_unit}
    if getattr(args, "patient_col", None):
        extra_params["patient_col"] = args.patient_col
    stats.attrs[PROVENANCE_ATTR]["parameters"].update(
        _cli_parameters(args, **extra_params)
    )
    if args.output:
        if args.output.endswith(".json"):
            from .provenance import to_json

            to_json(stats, args.output)
        else:
            stats.to_csv(
                args.output,
                sep="\t" if args.output.endswith(".tsv") else ",",
                index=False,
            )
    parameters = stats.attrs[PROVENANCE_ATTR]["parameters"]
    record = {
        "command": "interactions",
        "analysis_unit": args.analysis_unit,
        "n_units_tested": int(
            parameters["patient_count"]
            if args.analysis_unit == "patient"
            else table.shape[1]
        ),
        **dataframe_to_dict(stats, index=False),
    }
    record["n_significant"] = (
        int(stats["is_significant"].sum()) if "is_significant" in stats else 0
    )
    if args.output:
        record["output"] = args.output
    return record


def cmd_session_info(args: argparse.Namespace) -> dict[str, Any]:
    from .provenance import session_info

    return {"command": "session-info", **session_info()}


# --------------------------------------------------------------------------
# text rendering (non-JSON mode)
# --------------------------------------------------------------------------


def _print_text(record: dict[str, Any]) -> None:
    command = record.get("command")
    if command == "inspect":
        report = record.get("ingest_report") or {}
        print(
            f"{report.get('path')}: {record['n_events']} events, "
            f"{record['n_samples']} samples, {record['n_genes']} genes "
            f"({record['n_nonsynonymous_events']} nonsynonymous events)"
        )
        print(
            f"  source guess: {report.get('source')}; "
            f"genome build: {', '.join(report.get('genome_builds') or []) or 'unknown'}"
        )
        if record["n_patients"] is not None:
            print(
                f"  patients: {record['n_patients']} "
                f"({record['n_multi_sample_patients']} with several samples)"
            )
        for issue in report.get("issues") or []:
            print(f"  ISSUE: {issue}")
        for note in report.get("notes") or []:
            print(f"  note: {note}")
        print(
            "  top genes (nonsynonymous): "
            + ", ".join(
                f"{g['gene']} {g['mutated_samples']}"
                for g in record["top_genes_nonsynonymous"]
            )
        )
    elif command == "oncoplot":
        print(
            f"{record['n_features']} genes x {record['n_samples']} samples, "
            f"fill {record['fill_fraction']:.1%}; summary: {record['summary_path']}"
        )
    elif command == "interactions":
        print(
            f"{record['n_rows']} gene pairs tested on {record['n_units_tested']} "
            f"{record['analysis_unit']}s, "
            f"{record['n_significant']} significant"
        )
        for row in record["records"][:10]:
            print(
                f"  {row['gene1']} - {row['gene2']}: {row['interaction']}, "
                f"FDR={row['adjusted_p_value']}"
            )
    elif command == "session-info":
        print(
            f"pymaftools {record['pymaftools']} (Python {record['python']}, "
            f"{record['platform']})"
        )
        for name, value in record["dependencies"].items():
            print(f"  {name} {value}")
    for message in record.get("warnings") or []:
        print(f"  warning: {message}")
    for message in record.get("python_warnings") or []:
        print(f"  warning: {message}", file=sys.stderr)


# --------------------------------------------------------------------------
# parser / entry point
# --------------------------------------------------------------------------


def _add_maf_arguments(parser: argparse.ArgumentParser, validate_default: str) -> None:
    parser.add_argument("maf", help="MAF file (.maf, .maf.gz, tab or comma separated)")
    parser.add_argument(
        "--validate",
        choices=("strict", "warn", "off"),
        default=validate_default,
        help=f"read_maf validation mode (default: {validate_default})",
    )
    parser.add_argument(
        "--samples",
        metavar="FILE",
        help="full list of sequenced samples (one ID per line, or a table such as "
        "cBioPortal data_clinical_sample.txt); samples without events count in "
        "denominators. Without it the universe is the samples present in the MAF.",
    )
    parser.add_argument(
        "--sample-col",
        metavar="NAME",
        help="sample-ID column of a --samples table (default: SAMPLE_ID, "
        "Tumor_Sample_Barcode, ... or the first column)",
    )
    parser.add_argument(
        "--patient-col",
        metavar="NAME",
        help="patient-ID column of a --samples table (default: PATIENT_ID, "
        "patient_id, ... if present)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pymaftools",
        description="Inspect MAF files and draw/compute standard results.",
    )
    parser.add_argument(
        "--version", action="version", version=f"pymaftools {_installed_version()}"
    )
    parser.add_argument(
        "--json", action="store_true", help="print machine-readable JSON on stdout"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="ingest report and cohort overview")
    _add_maf_arguments(inspect, validate_default="warn")
    inspect.add_argument("--top", type=int, default=10, help="genes to list")
    inspect.set_defaults(func=cmd_inspect)

    onco = sub.add_parser(
        "oncoplot",
        help="draw an oncoplot (+ JSON summary)",
        description="Draw an oncoplot and write a JSON summary next to it: "
        "-o plot.png also writes plot.json (an existing file is overwritten) with "
        "the genes, sample count, fill fraction, warnings and provenance of the "
        "figure.",
    )
    _add_maf_arguments(onco, validate_default="strict")
    onco.add_argument(
        "-o",
        "--output",
        required=True,
        help="figure path (.png/.pdf/.svg); the summary goes to the same name with "
        ".json",
    )
    onco.add_argument("--top", type=int, default=20, help="most mutated genes to plot")
    onco.add_argument(
        "--all-classes",
        action="store_true",
        help="keep every Variant_Classification (default: nonsynonymous)",
    )
    onco.add_argument("--width", type=float, default=12.0, help="inches")
    onco.add_argument("--height", type=float, default=8.0, help="inches")
    onco.add_argument("--dpi", type=int, default=200)
    onco.set_defaults(func=cmd_oncoplot)

    inter = sub.add_parser(
        "interactions", help="co-occurrence / mutual exclusivity statistics"
    )
    _add_maf_arguments(inter, validate_default="strict")
    inter.add_argument("--top", type=int, default=25, help="most mutated genes to test")
    inter.add_argument("--alpha", type=float, default=0.05, help="BH-FDR threshold")
    inter.add_argument(
        "--analysis-unit",
        choices=("sample", "patient"),
        default="sample",
        help="statistical unit: test each sample independently (default) or merge "
        "samples per patient first (requires patient IDs via --samples)",
    )
    inter.add_argument(
        "--all-classes",
        action="store_true",
        help="keep every Variant_Classification (default: nonsynonymous)",
    )
    inter.add_argument(
        "-o", "--output", help="also write the table (.csv, .tsv or .json)"
    )
    inter.set_defaults(func=cmd_interactions)

    info = sub.add_parser("session-info", help="package and dependency versions")
    info.set_defaults(func=cmd_session_info)

    # Accept --json after the subcommand too (`pymaftools inspect x.maf --json`).
    for subparser in (inspect, onco, inter, info):
        subparser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="print machine-readable JSON on stdout",
        )
    return parser


def _installed_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pymaftools")
    except PackageNotFoundError:  # running from a source tree without metadata
        return "unknown"


def _envelope(record: dict[str, Any]) -> dict[str, Any]:
    """Put the schema and package versions first in every JSON record."""
    from .provenance import SCHEMA_VERSION

    return {
        "schema_version": SCHEMA_VERSION,
        "pymaftools_version": _installed_version(),
        **record,
    }


def _run(func: Callable[[argparse.Namespace], dict], args) -> tuple[int, dict]:
    from .core.maf_io import MAFValidationError

    # Library progress prints go to stderr so stdout stays pure JSON.
    with (
        warnings.catch_warnings(record=True) as caught,
        contextlib.redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        try:
            record = func(args)
            code = EXIT_OK
        except MAFValidationError as error:
            record = {
                "command": args.command,
                "error": "MAFValidationError",
                "message": str(error),
                "ingest_report": error.report.to_dict(),
            }
            code = EXIT_INVALID_INPUT
        except Exception as error:  # noqa: BLE001 - reported, not swallowed
            record = {
                "command": args.command,
                "error": type(error).__name__,
                "message": str(error),
            }
            code = EXIT_ERROR
    if "message" in record:
        record["message"] = _cli_wording(record["message"])
    if record.get("ingest_report"):
        report = record["ingest_report"]
        report["issues"] = [_cli_wording(issue) for issue in report["issues"]]
    messages = list(dict.fromkeys(_cli_wording(str(w.message)) for w in caught))
    if messages:
        record["python_warnings"] = messages
    return code, _envelope(record)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``pymaftools`` console script."""
    args = build_parser().parse_args(argv)
    code, record = _run(args.func, args)
    if args.json:
        from .provenance import to_json

        print(to_json(record))
    elif "error" in record:
        print(
            f"pymaftools {args.command}: {record['error']}: {record['message']}",
            file=sys.stderr,
        )
        for message in record.get("python_warnings") or []:
            print(f"  warning: {message}", file=sys.stderr)
    else:
        _print_text(record)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
