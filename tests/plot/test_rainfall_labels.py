from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools.plot.wes import plot_rainfall

# GRCh38 chromosome lengths in Mb: unequal widths are what squeeze 21 and 22.
LENGTHS_MB = dict(
    zip(
        [*map(str, range(1, 23)), "X", "Y"],
        [249, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133]
        + [114, 107, 102, 90, 83, 80, 59, 64, 47, 51, 156, 57],
    )
)


def _events(prefix=""):
    rows = [
        {
            "sample_ID": "tumour",
            "Chromosome": f"{prefix}{chrom}",
            "Start_Position": int(position),
            "Variant_Type": "SNP",
            "Reference_Allele": "C",
            "Tumor_Seq_Allele2": "T",
        }
        for chrom, length in LENGTHS_MB.items()
        for position in np.linspace(1, length * 1_000_000, 5)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("figsize", [(12, 4), (6, 3)])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("prefix", ["", "chr"])
def test_chromosome_labels_do_not_overlap(figsize, with_lengths, prefix):
    lengths = (
        {chrom: length * 1_000_000 for chrom, length in LENGTHS_MB.items()}
        if with_lengths
        else None
    )
    fig = plot_rainfall(_events(prefix), figsize=figsize, chrom_lengths=lengths)
    fig.draw_without_rendering()
    ax = fig.axes[0]
    labels = ax.get_xticklabels()
    assert [label.get_text() for label in labels] == list(LENGTHS_MB)
    boxes = {label.get_text(): label.get_window_extent() for label in labels}
    touching = [
        (a, b) for a, b in combinations(boxes, 2) if boxes[a].overlaps(boxes[b])
    ]
    assert touching == []
    xlabel_box = ax.xaxis.label.get_window_extent()
    assert all(box.y0 >= xlabel_box.y1 for box in boxes.values())
    assert all(box.y1 <= ax.title.get_window_extent().y0 for box in boxes.values())
    plt.close(fig)


def test_labels_with_room_stay_on_one_row():
    events = _events()
    events = events.loc[events["Chromosome"].isin(["1", "2", "3"])]
    fig = plot_rainfall(events)
    fig.draw_without_rendering()
    tops = {round(t.get_window_extent().y1) for t in fig.axes[0].get_xticklabels()}
    assert len(tops) == 1
    plt.close(fig)
