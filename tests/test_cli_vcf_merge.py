from __future__ import annotations

import json
from pathlib import Path

from pymaftools.cli import EXIT_ERROR, EXIT_OK, main


def _write(path: Path, text: str) -> Path:
    path.write_text(text.lstrip("\n"), encoding="utf-8")
    return path


def _make_sample_vcfs(tmp_path: Path) -> dict[str, Path]:
    mutect2 = _write(
        tmp_path / "case1.mutect2.vcf",
        """
##fileformat=VCFv4.2
##source=Mutect2
##tumor_sample=CASE1_T
##normal_sample=CASE1_N
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCASE1_N\tCASE1_T
chr1\t900\t.\tG\tC\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:40,0:0.0:40\t0/1:35,10:0.222:45
chr1\t10000\t.\tA\tT\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:50,0:0.0:50\t0/1:42,18:0.300:60
chr2\t5000\t.\tC\tA\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:45,0:0.0:45\t0/1:49,1:0.060:50
chr7\t3000\t.\tATG\tA\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:50,0:0.0:50\t0/1:40,12:0.231:52
""",
    )
    muse = _write(
        tmp_path / "case1.muse.vcf",
        """
##fileformat=VCFv4.2
##source=MuSE
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCASE1_T\tCASE1_N
chr1\t900\t.\tG\tC\t.\tPASS\t.\tGT:DP:AD:BQ:SS\t0/1:46:36,10:35,34:2\t0/0:40:40,0:35,0:0
chr1\t10000\t.\tA\tT\t.\tPASS\t.\tGT:DP:AD:BQ:SS\t0/1:58:40,18:34,33:2\t0/0:48:48,0:35,0:0
chr2\t5000\t.\tC\tA\t.\tPASS\t.\tGT:DP:AD:BQ:SS\t0/1:50:49,1:34,30:2\t0/0:45:45,0:35,0:0
chr3\t2000\t.\tT\tG\t.\tPASS\t.\tGT:DP:AD:BQ:SS\t0/1:60:45,15:35,34:2\t0/0:50:50,0:35,0:0
""",
    )
    varscan_snp = _write(
        tmp_path / "case1.varscan.snp.vcf",
        """
##fileformat=VCFv4.2
##source=VarScan2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR
chr1\t10000\t.\tA\tT\t.\tPASS\tSOMATIC\tGT:GQ:DP:RD:AD:FREQ:DP4\t0/0:.:50:50:0:0%:25,25,0,0\t0/1:.:60:42:18:30.0%:21,21,9,9
""",
    )
    varscan_indel = _write(
        tmp_path / "case1.varscan.indel.vcf",
        """
##fileformat=VCFv4.2
##source=VarScan2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR
""",
    )
    pindel = _write(
        tmp_path / "case1.pindel.vcf",
        """
##fileformat=VCFv4.2
##source=pindel
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCASE1_N\tCASE1_T
chr7\t3000\t.\tATG\tA\t.\tPASS\t.\tGT:AD\t0/0:50,0\t0/1:40,12
""",
    )
    return {
        "mutect2": mutect2,
        "muse": muse,
        "varscan_snp": varscan_snp,
        "varscan_indel": varscan_indel,
        "pindel": pindel,
    }


def test_cli_vcf_merge_named_callers_and_json_summary(tmp_path, capsys):
    vcfs = _make_sample_vcfs(tmp_path)
    out_vcf = tmp_path / "out" / "case1.harmonized.vcf"
    summary_json = tmp_path / "out" / "case1.summary.json"

    code = main(
        [
            "vcf-merge",
            "--mutect2",
            str(vcfs["mutect2"]),
            "--muse",
            str(vcfs["muse"]),
            "--varscan",
            str(vcfs["varscan_snp"]),
            "--varscan",
            str(vcfs["varscan_indel"]),
            "--pindel",
            str(vcfs["pindel"]),
            "--min-dp",
            "30",
            "--min-ad",
            "3",
            "--min-af",
            "0.05",
            "--min-callers",
            "2",
            "--tumor-id",
            "CASE1_T",
            "--normal-id",
            "CASE1_N",
            "-o",
            str(out_vcf),
            "--summary-json",
            str(summary_json),
            "--json",
        ]
    )

    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "vcf-merge"
    assert payload["n_consensus_variants"] == 3
    assert payload["summary"]["snv_consensus_count"] == 2
    assert payload["summary"]["indel_consensus_count"] == 1
    assert summary_json.exists()

    lines = out_vcf.read_text(encoding="utf-8").splitlines()
    assert "##tumor_sample=CASE1_T" in lines
    assert "##normal_sample=CASE1_N" in lines
    data_lines = [line for line in lines if not line.startswith("#")]
    assert len(data_lines) == 3
    # Natural genomic coordinate ordering: chr1:900 before chr1:10000
    coords = [(ln.split("\t")[0], int(ln.split("\t")[1])) for ln in data_lines]
    assert coords == [("chr1", 900), ("chr1", 10000), ("chr7", 3000)]


def test_cli_vcf_merge_positional_autodetect(tmp_path, capsys):
    vcfs = _make_sample_vcfs(tmp_path)
    out_vcf = tmp_path / "auto.vcf"

    code = main(
        [
            "vcf-merge",
            str(vcfs["mutect2"]),
            str(vcfs["muse"]),
            "-o",
            str(out_vcf),
        ]
    )
    assert code == EXIT_OK
    out_text = capsys.readouterr().out
    assert "2 consensus variants" in out_text
    assert out_vcf.exists()


def test_cli_vcf_merge_requires_at_least_one_input(tmp_path, capsys):
    code = main(["vcf-merge", "-o", str(tmp_path / "empty.vcf"), "--json"])
    assert code == EXIT_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "ValueError"
