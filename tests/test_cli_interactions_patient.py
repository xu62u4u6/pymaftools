"""CLI ``interactions --analysis-unit patient`` and ``--patient-col`` support."""

from __future__ import annotations

import json
import warnings

import pandas as pd
import pytest

from pymaftools import MAF, SampleManifest
from pymaftools.cli import EXIT_ERROR, EXIT_OK, main as cli_main
from pymaftools.plot.wes import somatic_interactions


def _run_cli(capsys, *argv):
    code = cli_main([str(arg) for arg in argv])
    return code, capsys.readouterr().out


def _write_repeated_patient_maf(path) -> list[tuple[str, str]]:
    """6 samples from 4 patients (P1 and P2 each have 2 samples) across 4 genes."""
    rows = [
        # P1 carries G1 in S1a and G2 in S1b (co-occur at patient level, not sample level)
        ("G1", "S1a", "Missense_Mutation"),
        ("G2", "S1b", "Missense_Mutation"),
        # P2 carries G1 & G3 in both samples (duplicated counts if sample unit)
        ("G1", "S2a", "Missense_Mutation"),
        ("G3", "S2a", "Missense_Mutation"),
        ("G1", "S2b", "Missense_Mutation"),
        ("G3", "S2b", "Missense_Mutation"),
        # P3 carries G2 & G4
        ("G2", "S3a", "Missense_Mutation"),
        ("G4", "S3a", "Missense_Mutation"),
        # P4 carries G4
        ("G4", "S4a", "Missense_Mutation"),
    ]
    frame = pd.DataFrame(
        [
            {
                "Hugo_Symbol": gene,
                "Chromosome": "chr1",
                "Start_Position": 1000 + i * 100,
                "End_Position": 1000 + i * 100,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": cls,
                "Variant_Type": "SNP",
                "Tumor_Sample_Barcode": sample,
            }
            for i, (gene, sample, cls) in enumerate(rows)
        ]
    )
    frame.to_csv(path, sep="\t", index=False)
    return [
        ("P1", "S1a"),
        ("P1", "S1b"),
        ("P2", "S2a"),
        ("P2", "S2b"),
        ("P3", "S3a"),
        ("P4", "S4a"),
    ]


@pytest.mark.parametrize("header", ["PATIENT_ID\tSAMPLE_ID", "patient_id\tsample_id"])
def test_cli_interactions_patient_unit_merges_samples_and_matches_api(
    capsys, tmp_path, header
):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)
    # Include a zero-event sample from a fifth patient P5.
    all_pairs = [*pairs, ("P5", "S5_zero")]
    samples_path = tmp_path / "clinical.tsv"
    samples_path.write_text(
        f"#clinical sample sheet\n{header}\n"
        + "".join(f"{patient}\t{sample}\n" for patient, sample in all_pairs)
    )

    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        samples_path,
        "--top",
        "4",
        "--analysis-unit",
        "patient",
        "--json",
    )
    assert code == EXIT_OK
    record = json.loads(out)

    params = record["provenance"]["parameters"]
    assert params["analysis_unit"] == "patient"
    assert params["patient_id_source"] == "sample_manifest"
    assert params["sample_count"] == 7
    assert params["patient_count"] == 5
    assert {r["jointly_observed"] for r in record["records"]} == {5}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        maf = MAF.read_maf(str(maf_path))
        manifest = SampleManifest(
            pd.DataFrame(
                {"patient_id": [p for p, _ in all_pairs], "eligible": True},
                index=[s for _, s in all_pairs],
            )
        )
        expected = somatic_interactions(
            maf.to_gene_table(sample_manifest=manifest),
            top=4,
            analysis_unit="patient",
        )
    # The CLI orders tied FDR values by the raw p-value.
    expected = expected.sort_values(["adjusted_p_value", "p_value"])

    assert record["n_rows"] == len(expected)
    assert [r["p_value"] for r in record["records"]] == pytest.approx(
        expected["p_value"].tolist()
    )
    assert [r["both_mutated"] for r in record["records"]] == expected[
        "both_mutated"
    ].tolist()
    assert not any(
        "several samples in this table" in w for w in record.get("python_warnings", [])
    )


def test_cli_interactions_explicit_patient_col(capsys, tmp_path):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)
    samples_path = tmp_path / "cases.csv"
    samples_path.write_text(
        "case_uid,tumor_barcode\n"
        + "".join(f"{patient},{sample}\n" for patient, sample in pairs)
    )

    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        samples_path,
        "--sample-col",
        "tumor_barcode",
        "--patient-col",
        "case_uid",
        "--analysis-unit",
        "patient",
        "--top",
        "4",
        "--json",
    )
    assert code == EXIT_OK
    record = json.loads(out)
    params = record["provenance"]["parameters"]
    assert params["analysis_unit"] == "patient"
    assert params["patient_col"] == "case_uid"
    assert params["patient_id_source"] == "sample_manifest"
    assert {r["jointly_observed"] for r in record["records"]} == {4}


def test_cli_interactions_sample_unit_warns_with_cli_fix_hint(capsys, tmp_path):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)
    samples_path = tmp_path / "clinical.tsv"
    samples_path.write_text(
        "PATIENT_ID\tSAMPLE_ID\n"
        + "".join(f"{patient}\t{sample}\n" for patient, sample in pairs)
    )

    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        samples_path,
        "--top",
        "4",
        "--json",
    )
    assert code == EXIT_OK
    record = json.loads(out)
    assert record["provenance"]["parameters"]["analysis_unit"] == "sample"
    assert {r["jointly_observed"] for r in record["records"]} == {6}
    repeated_warnings = [
        w for w in record["python_warnings"] if "several samples in this table" in w
    ]
    assert len(repeated_warnings) == 1
    assert "--analysis-unit patient" in repeated_warnings[0]


def test_cli_interactions_tcga_barcode_warning_suggests_samples_flag(capsys, tmp_path):
    maf_path = tmp_path / "tcga.maf"
    barcodes = [
        ("G1", "TCGA-05-0001-01A"),
        ("G2", "TCGA-05-0001-02A"),
        ("G1", "TCGA-05-0002-01A"),
        ("G2", "TCGA-05-0003-01A"),
    ]
    frame = pd.DataFrame(
        [
            {
                "Hugo_Symbol": gene,
                "Chromosome": "chr1",
                "Start_Position": 1000 + i * 100,
                "End_Position": 1000 + i * 100,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": "Missense_Mutation",
                "Variant_Type": "SNP",
                "Tumor_Sample_Barcode": sample,
            }
            for i, (gene, sample) in enumerate(barcodes)
        ]
    )
    frame.to_csv(maf_path, sep="\t", index=False)

    code, out = _run_cli(capsys, "interactions", maf_path, "--top", "2", "--json")
    assert code == EXIT_OK
    record = json.loads(out)
    repeated_warnings = [
        w for w in record["python_warnings"] if "several samples in this table" in w
    ]
    assert len(repeated_warnings) == 1
    assert "--samples" in repeated_warnings[0]
    assert "--analysis-unit patient" in repeated_warnings[0]


def test_cli_interactions_patient_unit_without_patient_ids_errors(capsys, tmp_path):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)

    # No --samples at all
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--analysis-unit",
        "patient",
        "--json",
    )
    assert code == EXIT_ERROR
    record = json.loads(out)
    assert record["error"] == "ValueError"
    assert "--samples" in record["message"]
    assert "--patient-col" in record["message"]

    # Plain --samples list without patient column
    plain_samples = tmp_path / "samples.txt"
    plain_samples.write_text("\n".join(s for _, s in pairs) + "\n")
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        plain_samples,
        "--analysis-unit",
        "patient",
        "--json",
    )
    assert code == EXIT_ERROR
    record = json.loads(out)
    assert record["error"] == "ValueError"
    assert "--samples" in record["message"]
    assert "--patient-col" in record["message"]


def test_cli_interactions_patient_col_errors(capsys, tmp_path):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)

    # Plain list with --patient-col
    plain = tmp_path / "plain.txt"
    plain.write_text("\n".join(s for _, s in pairs) + "\n")
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        plain,
        "--patient-col",
        "PATIENT_ID",
        "--json",
    )
    assert code == EXIT_ERROR
    assert "plain ID list" in json.loads(out)["message"]

    # Missing column name
    clinical = tmp_path / "clinical.tsv"
    clinical.write_text(
        "PATIENT_ID\tSAMPLE_ID\n" + "".join(f"{p}\t{s}\n" for p, s in pairs)
    )
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        clinical,
        "--patient-col",
        "NO_SUCH_COL",
        "--json",
    )
    assert code == EXIT_ERROR
    assert "not in the header" in json.loads(out)["message"]


def test_cli_interactions_missing_patient_id_behaviour(capsys, tmp_path):
    maf_path = tmp_path / "cohort.maf"
    pairs = _write_repeated_patient_maf(maf_path)
    clinical = tmp_path / "partial.tsv"
    lines = ["PATIENT_ID\tSAMPLE_ID"]
    for i, (patient, sample) in enumerate(pairs):
        lines.append(f"{'' if i == 0 else patient}\t{sample}")
    clinical.write_text("\n".join(lines) + "\n")

    # Patient mode fails loudly naming the offending sample.
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        clinical,
        "--analysis-unit",
        "patient",
        "--json",
    )
    assert code == EXIT_ERROR
    assert "S1a" in json.loads(out)["message"]

    # Default sample mode warns and proceeds without attaching patient IDs.
    code, out = _run_cli(
        capsys,
        "interactions",
        maf_path,
        "--samples",
        clinical,
        "--top",
        "4",
        "--json",
    )
    assert code == EXIT_OK
    record = json.loads(out)
    assert any("missing values" in w for w in record["python_warnings"])
    assert "patient_id_source" not in record["provenance"]["parameters"]
