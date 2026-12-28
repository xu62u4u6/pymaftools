"""CLI JSON fields, message wording and oncoplot output (issue #112)."""

from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from pymaftools.cli import EXIT_ERROR, EXIT_OK, build_parser, main as cli_main

# Python-only advice: a method call, or a keyword argument.
PYTHON_ADVICE = re.compile(
    r"\b(?:table|maf|MAF)\.\w+|render\(|\b(?:top|alpha|analysis_unit|validate|"
    r"deduplicate|show_sample_labels|burden_strata|sample_ID)=|figsize"
)


def _run_json(capsys, *argv):
    code = cli_main([*(str(arg) for arg in argv), "--json"])
    return code, json.loads(capsys.readouterr().out)


def _write_maf(path, events, **columns):
    """``events`` holds ``(gene, sample, variant class)`` rows."""
    pd.DataFrame(
        [
            {
                "Hugo_Symbol": gene,
                "Chromosome": "chr1",
                "Start_Position": 1000 + 10 * i,
                "End_Position": 1000 + 10 * i,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": variant_class,
                "Variant_Type": "SNP",
                "Tumor_Sample_Barcode": sample,
                **columns,
            }
            for i, (gene, sample, variant_class) in enumerate(events)
        ]
    ).to_csv(path, sep="\t", index=False)
    return path


@pytest.fixture
def cohort(tmp_path):
    """60 samples of 50 patients (10 patients have two), some without events."""
    genes_of = {
        "G1": range(0, 30),
        "G2": range(15, 40),
        "G3": range(5, 25),
        "G4": range(28, 50),
        "G5": [1, 2, 44],
    }
    events = [
        (gene, f"S{i:02d}", "Missense_Mutation")
        for gene, samples in genes_of.items()
        for i in samples
    ]
    clinical = tmp_path / "clinical.tsv"
    clinical.write_text(
        "PATIENT_ID\tSAMPLE_ID\n"
        + "".join(f"P{i % 50:02d}\tS{i:02d}\n" for i in range(60))
    )
    return _write_maf(tmp_path / "cohort.maf", events), clinical


# --- interactions ----------------------------------------------------------


@pytest.mark.parametrize("unit, count", [("sample", 60), ("patient", 50)])
def test_interactions_reports_the_tested_unit_first(capsys, cohort, unit, count):
    maf, clinical = cohort
    code, record = _run_json(
        capsys, "interactions", maf, "--samples", clinical, "--analysis-unit", unit
    )
    assert code == EXIT_OK
    assert list(record)[:5] == [
        "schema_version",
        "pymaftools_version",
        "command",
        "analysis_unit",
        "n_units_tested",
    ]
    assert record["analysis_unit"] == unit
    assert record["n_units_tested"] == count
    assert {row["jointly_observed"] for row in record["records"]} == {count}
    # The older, nested location keeps working.
    parameters = record["provenance"]["parameters"]
    assert parameters["analysis_unit"] == unit
    assert parameters["patient_count"] == 50
    assert parameters["sample_count"] == 60


def test_interactions_orders_tied_fdr_by_p_value(capsys, cohort, tmp_path):
    maf, clinical = cohort
    output = tmp_path / "pairs.csv"
    _, record = _run_json(
        capsys, "interactions", maf, "--samples", clinical, "-o", output
    )
    keys = [(row["adjusted_p_value"], row["p_value"]) for row in record["records"]]
    fdr = [key[0] for key in keys]
    assert len(set(fdr)) < len(set(keys)), "fixture must contain tied FDR values"
    assert keys == sorted(keys)
    written = pd.read_csv(output)
    assert list(zip(written["gene1"], written["gene2"])) == [
        (row["gene1"], row["gene2"]) for row in record["records"]
    ]


def test_interactions_with_one_gene_still_reports_units(capsys, tmp_path):
    maf = _write_maf(tmp_path / "one.maf", [("G1", "S1", "Missense_Mutation")])
    code, record = _run_json(capsys, "interactions", maf)
    assert code == EXIT_OK
    assert (record["n_rows"], record["n_units_tested"]) == (0, 1)


# --- inspect ---------------------------------------------------------------


def test_inspect_reports_patients(capsys, cohort):
    maf, clinical = cohort
    code, record = _run_json(capsys, "inspect", maf, "--samples", clinical)
    assert code == EXIT_OK
    assert record["n_samples"] == 60
    assert record["n_patients"] == 50
    assert record["n_multi_sample_patients"] == 10

    assert cli_main(["inspect", str(maf), "--samples", str(clinical)]) == EXIT_OK
    assert "patients: 50 (10 with several samples)" in capsys.readouterr().out


def test_inspect_without_patient_ids_reports_unknown(capsys, cohort, tmp_path):
    maf, _ = cohort
    plain = tmp_path / "samples.txt"
    plain.write_text("\n".join(f"S{i:02d}" for i in range(60)))
    for arguments in ([], ["--samples", plain]):
        _, record = _run_json(capsys, "inspect", maf, *arguments)
        assert record["n_patients"] is None
        assert record["n_multi_sample_patients"] is None


# --- message wording -------------------------------------------------------


def _messages(record):
    report = record.get("ingest_report") or {}
    return [
        *record.get("python_warnings", []),
        *record.get("warnings", []),
        *report.get("issues", []),
        *([record["message"]] if "message" in record else []),
    ]


def _repeated_patient(maf, clinical, tmp_path):
    return ["interactions", maf, "--samples", clinical]


def _pervasive_cooccurrence(maf, clinical, tmp_path):
    events = [
        (f"G{gene}", f"S{i:02d}", "Silent") for gene in range(6) for i in range(15)
    ]
    samples = tmp_path / "all.txt"
    samples.write_text("\n".join(f"S{i:02d}" for i in range(60)))
    path = _write_maf(tmp_path / "burden.maf", events)
    return ["interactions", path, "--samples", samples, "--all-classes"]


def _bad_top(maf, clinical, tmp_path):
    return ["interactions", maf, "--top", 0]


def _bad_alpha(maf, clinical, tmp_path):
    return ["interactions", maf, "--alpha", 2]


def _hidden_labels(maf, clinical, tmp_path):
    arguments = ["--samples", clinical, "--width", 4, "--height", 3, "--dpi", 10]
    return ["oncoplot", maf, "-o", tmp_path / "plot.png", *arguments]


def _duplicate_rows(maf, clinical, tmp_path):
    frame = pd.read_csv(maf, sep="\t")
    frame["Tumor_Sample_Barcode"] = "TUMOR"
    path = tmp_path / "duplicates.maf"
    pd.concat([frame, frame]).to_csv(path, sep="\t", index=False)
    return ["interactions", path]


@pytest.mark.parametrize(
    "arguments, advice",
    [
        (_repeated_patient, "pass --analysis-unit patient"),
        (_pervasive_cooccurrence, "excluding hypermutators"),
        (_pervasive_cooccurrence, "leave out --all-classes"),
        (_bad_top, "--top 25"),
        (_bad_alpha, "--alpha 0.05"),
        (_hidden_labels, "sample labels auto-hidden (60 samples > 50)"),
        (_hidden_labels, "raise --width or --dpi"),
        (_duplicate_rows, "--validate warn"),
        (_duplicate_rows, "Drop them from the file first"),
    ],
)
def test_messages_name_cli_flags_not_python_calls(
    capsys, cohort, tmp_path, arguments, advice
):
    _, record = _run_json(capsys, *arguments(*cohort, tmp_path))
    messages = _messages(record)
    assert any(advice in message for message in messages), messages
    leaks = [message for message in messages if PYTHON_ADVICE.search(message)]
    assert not leaks


def test_every_flag_named_in_a_message_exists():
    from pymaftools import cli

    known = set()
    for action in build_parser()._subparsers._group_actions:
        for subparser in action.choices.values():
            known |= set(subparser._option_string_actions)
    advice = " ".join(replacement for _, replacement in cli._CLI_WORDING)
    assert set(re.findall(r"--[a-z-]+", advice)) <= known


# --- oncoplot --------------------------------------------------------------


@pytest.fixture
def drawn_legends(monkeypatch):
    """Legends of each OncoPlot at the moment it is saved."""
    from pymaftools.plot.OncoPlot import OncoPlot

    legends = []
    save = OncoPlot.save

    def record_legends(self, *args, **kwargs):
        legends.append(
            {
                name: dict(self.legend_manager.legend_dict[name])
                for name in self.get_legend_names()
            }
        )
        return save(self, *args, **kwargs)

    monkeypatch.setattr(OncoPlot, "save", record_legends)
    return legends


@pytest.mark.parametrize("only_class", ["Missense_Mutation", "Nonsense_Mutation"])
def test_oncoplot_single_class_has_one_legend(
    capsys, tmp_path, drawn_legends, only_class
):
    events = [(f"G{i % 3}", f"S{i}", only_class) for i in range(12)]
    maf = _write_maf(tmp_path / "one.maf", [*events, ("G0", "S0", only_class)])
    code, _ = _run_json(
        capsys, "oncoplot", maf, "-o", tmp_path / "one.png", "--dpi", 40
    )
    assert code == EXIT_OK
    (legends,) = drawn_legends
    assert list(legends) == ["Mutation"]
    assert only_class in legends["Mutation"]


def test_oncoplot_keeps_bar_legend_for_classes_outside_the_matrix(
    capsys, tmp_path, drawn_legends
):
    # Only G0 is drawn (Missense), but the bars also count G1 (Truncating).
    events = [("G0", f"S{i}", "Missense_Mutation") for i in range(6)]
    maf = _write_maf(tmp_path / "two.maf", [*events, ("G1", "S0", "Nonsense_Mutation")])
    arguments = ["--top", 1, "--dpi", 40]
    _run_json(capsys, "oncoplot", maf, "-o", tmp_path / "two.png", *arguments)
    (legends,) = drawn_legends
    assert set(legends["mutations_count"]) == {"Missense", "Truncating"}


def test_oncoplot_sidecar_carries_the_cli_wording(capsys, cohort, tmp_path):
    _run_json(capsys, *_hidden_labels(*cohort, tmp_path))
    sidecar = json.loads((tmp_path / "plot.json").read_text())
    assert any("auto-hidden" in warning for warning in sidecar["warnings"])
    assert not any(PYTHON_ADVICE.search(w) for w in sidecar["warnings"])


def test_oncoplot_help_documents_the_sidecar(capsys):
    with pytest.raises(SystemExit):
        cli_main(["oncoplot", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "plot.json" in text
    assert "overwritten" in text


def test_error_exit_code_is_unchanged(capsys, cohort):
    code, record = _run_json(capsys, "interactions", cohort[0], "--top", 0)
    assert code == EXIT_ERROR
    assert record["error"] == "ValueError"
