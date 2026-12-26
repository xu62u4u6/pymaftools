"""Regression tests for order-independent VCF deduplication."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymaftools.core.VCF import VCF
from pymaftools.io.vcf import deduplicate_vcf_dataframe, merge_caller_vcfs


def _make_vcf_df(rows: list[dict], *, caller: str = "mutect2") -> VCF:
    base = {
        "chrom": "chr1",
        "pos": 100,
        "ref": "A",
        "alt": "G",
        "variant_type": "SNV",
        "filter": "PASS",
        "caller": caller,
        "tumor_dp": 50,
        "tumor_ref": 40,
        "tumor_ad": 10,
        "tumor_af": 0.2,
        "normal_dp": 50,
        "normal_ref": 50,
        "normal_ad": 0,
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    frame.index = (
        frame["chrom"]
        + "|"
        + frame["pos"].astype(str)
        + "|"
        + frame["ref"]
        + "|"
        + frame["alt"]
    )
    vcf = VCF(frame)
    vcf.header = {"caller": caller, "tumor_sample": "TUMOR", "normal_sample": "NORMAL"}
    return vcf


def _write_mutect2_vcf(path, records: list[str]) -> None:
    lines = [
        "##fileformat=VCFv4.2",
        "##tumor_sample=TUMOR",
        "##normal_sample=NORMAL",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR",
        *records,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_deduplicate_vcf_dataframe_preserves_unique_and_empty():
    empty = _make_vcf_df([{}]).iloc[0:0]
    assert deduplicate_vcf_dataframe(empty).empty

    unique = _make_vcf_df(
        [
            {"pos": 300, "tumor_dp": 20},
            {"pos": 100, "tumor_dp": 90},
            {"pos": 200, "tumor_dp": 50},
        ]
    )
    result = deduplicate_vcf_dataframe(unique)
    assert list(result.index) == list(unique.index)
    pd.testing.assert_frame_equal(result, unique)


def test_deduplicate_vcf_dataframe_ranks_by_metrics_then_text_not_order():
    rows = [
        # chr1|100|A|G: tumor_dp wins (100 > 90 > NaN)
        {"pos": 100, "tumor_dp": np.nan, "tumor_ad": 99, "tumor_af": 0.99},
        {"pos": 100, "tumor_dp": 90, "tumor_ad": 50, "tumor_af": 0.55},
        {"pos": 100, "tumor_dp": 100, "tumor_ad": 10, "tumor_af": 0.10},
        # chr1|200|A|G: tumor_dp tied -> tumor_ad wins (25 > 10)
        {"pos": 200, "tumor_dp": 80, "tumor_ad": 10, "tumor_af": 0.9},
        {"pos": 200, "tumor_dp": 80, "tumor_ad": 25, "tumor_af": 0.3},
        # chr1|300|A|G: dp & ad tied -> tumor_af wins (0.4 > 0.2 > NaN)
        {"pos": 300, "tumor_dp": 80, "tumor_ad": 20, "tumor_af": np.nan},
        {"pos": 300, "tumor_dp": 80, "tumor_ad": 20, "tumor_af": 0.2},
        {"pos": 300, "tumor_dp": 80, "tumor_ad": 20, "tumor_af": 0.4},
        # chr1|400|A|G: all metrics tied -> lexicographical content wins ("PASS" < "low_qual")
        {"pos": 400, "tumor_dp": 50, "tumor_ad": 10, "tumor_af": 0.2, "filter": "low_qual"},
        {"pos": 400, "tumor_dp": 50, "tumor_ad": 10, "tumor_af": 0.2, "filter": "PASS"},
    ]
    forward = _make_vcf_df(rows)
    reversed_df = _make_vcf_df(list(reversed(rows)))

    dedup_fwd = deduplicate_vcf_dataframe(forward).sort_index()
    dedup_rev = deduplicate_vcf_dataframe(reversed_df).sort_index()

    pd.testing.assert_frame_equal(dedup_fwd, dedup_rev)
    assert dedup_fwd.loc["chr1|100|A|G", "tumor_dp"] == 100
    assert dedup_fwd.loc["chr1|200|A|G", "tumor_ad"] == 25
    assert dedup_fwd.loc["chr1|300|A|G", "tumor_af"] == pytest.approx(0.4)
    assert dedup_fwd.loc["chr1|400|A|G", "filter"] == "PASS"


def test_read_vcf_multifile_dedup_is_independent_of_file_order(tmp_path):
    file_low = tmp_path / "low_dp.vcf"
    file_high = tmp_path / "high_dp.vcf"

    _write_mutect2_vcf(
        file_low,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:40,0:0.0:40\t0/1:30,10:0.25:40",
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:50,0:0.0:50\t0/1:35,15:0.30:50",
        ],
    )
    _write_mutect2_vcf(
        file_high,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:50,0:0.0:50\t0/1:70,30:0.30:100",
            "chr1\t300\t.\tG\tA\t.\tPASS\t.\tGT:AD:AF:DP\t0/0:60,0:0.0:60\t0/1:45,15:0.25:60",
        ],
    )

    ab = VCF.read_vcf([file_low, file_high], caller="mutect2").sort_index()
    ba = VCF.read_vcf([file_high, file_low], caller="mutect2").sort_index()

    pd.testing.assert_frame_equal(pd.DataFrame(ab), pd.DataFrame(ba))
    assert ab.loc["chr1|100|A|G", "tumor_dp"] == 100
    assert ab.loc["chr1|100|A|G", "tumor_ad"] == 30


def test_merge_caller_vcfs_within_caller_dedup_is_order_independent():
    caller1_rows = [
        {"pos": 100, "tumor_dp": 40, "tumor_ref": 30, "tumor_ad": 10, "tumor_af": 0.25},
        {"pos": 100, "tumor_dp": 120, "tumor_ref": 90, "tumor_ad": 30, "tumor_af": 0.25},
    ]
    caller2 = _make_vcf_df(
        [
            {"pos": 100, "tumor_dp": 60, "tumor_ref": 45, "tumor_ad": 15, "tumor_af": 0.25},
        ],
        caller="strelka2",
    )

    merged_fwd = merge_caller_vcfs(
        [_make_vcf_df(caller1_rows, caller="mutect2"), caller2],
        min_callers=2,
        aggregation="priority",
    )
    merged_rev = merge_caller_vcfs(
        [_make_vcf_df(list(reversed(caller1_rows)), caller="mutect2"), caller2],
        min_callers=2,
        aggregation="priority",
    )

    pd.testing.assert_frame_equal(merged_fwd, merged_rev)
    assert merged_fwd.loc["chr1|100|A|G", "tumor_dp"] == 120
    assert merged_fwd.loc["chr1|100|A|G", "callers"] == "mutect2;strelka2"
    assert merged_fwd.loc["chr1|100|A|G", "n_callers"] == 2


def test_merge_caller_vcfs_preserves_cross_caller_priority_order():
    mutect2 = _make_vcf_df(
        [{"pos": 100, "tumor_dp": 50, "tumor_ref": 40, "tumor_ad": 10, "tumor_af": 0.2}],
        caller="mutect2",
    )
    strelka2 = _make_vcf_df(
        [{"pos": 100, "tumor_dp": 200, "tumor_ref": 160, "tumor_ad": 40, "tumor_af": 0.2}],
        caller="strelka2",
    )

    mutect_first = merge_caller_vcfs(
        [mutect2, strelka2], min_callers=2, aggregation="priority"
    )
    strelka_first = merge_caller_vcfs(
        [strelka2, mutect2], min_callers=2, aggregation="priority"
    )

    assert mutect_first.loc["chr1|100|A|G", "caller"] == "mutect2"
    assert mutect_first.loc["chr1|100|A|G", "tumor_dp"] == 50
    assert strelka_first.loc["chr1|100|A|G", "caller"] == "strelka2"
    assert strelka_first.loc["chr1|100|A|G", "tumor_dp"] == 200
