"""Rainfall plot keeps title, axis labels, and legend inside small figures."""

from __future__ import annotations

from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools.plot.wes import plot_rainfall

LENGTHS_MB = dict(
    zip(
        [*map(str, range(1, 23)), "X", "Y"],
        [249, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133]
        + [114, 107, 102, 90, 83, 80, 59, 64, 47, 51, 156, 57],
    )
)
SUBS = [("C", "A"), ("C", "G"), ("C", "T"), ("T", "A"), ("T", "C"), ("T", "G")]


def _rainfall_events(*, with_kataegis: bool = False) -> pd.DataFrame:
    rows = [
        {
            "sample_ID": "tumour_sample_01",
            "Chromosome": chrom,
            "Start_Position": int(position),
            "Variant_Type": "SNP",
            "Reference_Allele": SUBS[idx % 6][0],
            "Tumor_Seq_Allele2": SUBS[idx % 6][1],
        }
        for idx, (chrom, length) in enumerate(LENGTHS_MB.items())
        for position in np.linspace(1, length * 1_000_000, 5)
    ]
    if with_kataegis:
        for k in range(8):
            rows.append(
                {
                    "sample_ID": "tumour_sample_01",
                    "Chromosome": "3",
                    "Start_Position": 50_000_000 + k * 200,
                    "Variant_Type": "SNP",
                    "Reference_Allele": "C",
                    "Tumor_Seq_Allele2": "T",
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("figsize", [(6, 3), (12, 4)])
@pytest.mark.parametrize(
    ("with_kataegis", "detect_kataegis"),
    [(False, True), (True, True), (False, False)],
    ids=["no_kataegis", "with_kataegis", "kataegis_off"],
)
def test_rainfall_elements_fit_inside_figure_without_overlap(
    figsize, with_kataegis, detect_kataegis
):
    lengths = {chrom: length * 1_000_000 for chrom, length in LENGTHS_MB.items()}
    fig = plot_rainfall(
        _rainfall_events(with_kataegis=with_kataegis),
        figsize=figsize,
        chrom_lengths=lengths,
        detect_kataegis=detect_kataegis,
    )
    try:
        fig.draw_without_rendering()
        canvas_bbox = fig.bbox
        ax, legend_ax = fig.axes

        named_artists = {
            "title": ax.title,
            "ylabel": ax.yaxis.label,
            "xlabel": ax.xaxis.label,
            **{f"legend[{i}]": text for i, text in enumerate(legend_ax.texts)},
        }
        boxes = {
            name: artist.get_window_extent() for name, artist in named_artists.items()
        }

        for name, box in boxes.items():
            assert canvas_bbox.contains(box.x0, box.y0), (
                f"{name} clips bottom/left of {canvas_bbox.bounds}: {box.bounds}"
            )
            assert canvas_bbox.contains(box.x1, box.y1), (
                f"{name} clips top/right of {canvas_bbox.bounds}: {box.bounds}"
            )

        for first, second in combinations(boxes, 2):
            assert not boxes[first].overlaps(boxes[second]), (
                f"{first} {boxes[first].bounds} overlaps "
                f"{second} {boxes[second].bounds}"
            )

        ax_box = ax.get_window_extent()
        for name, box in boxes.items():
            if name.startswith("legend["):
                assert not box.overlaps(ax_box), f"{name} overlaps plot axes"

        xtick_boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
        for xtick_box in xtick_boxes:
            assert not xtick_box.overlaps(boxes["title"])
            assert not xtick_box.overlaps(boxes["xlabel"])
            assert not xtick_box.overlaps(boxes["ylabel"])
    finally:
        plt.close(fig)
