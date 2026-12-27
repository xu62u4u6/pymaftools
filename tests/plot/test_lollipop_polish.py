"""Readable lollipops: visible domains, in-box names, hotspot labels (#102)."""

from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.plot.LollipopPlot import (
    LollipopPlot,
    _readable_ink,
    _segments_cross,
    _widest_uncovered_span,
)

KEAP1_CHANGES = {
    "p.G333C": 3,
    "p.R470C": 2,
    "p.Q193*": 1,
    "p.R320Q": 1,
    "p.G430C": 1,
}
TP53_CHANGES = {
    "p.R175H": 3,
    "p.R248Q": 2,
    "p.G245S": 1,
    "p.R273H": 1,
    "p.R282*": 1,
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _gene_maf(gene: str, length: int, changes: dict[str, int]) -> MAF:
    """``count`` mutations per protein change, each in its own sample."""
    names = [name for name, count in changes.items() for _ in range(count)]
    return MAF(
        pd.DataFrame(
            {
                "Hugo_Symbol": gene,
                "sample_ID": [f"S{number}" for number in range(len(names))],
                "Variant_Classification": [
                    "Nonsense_Mutation" if name.endswith("*") else "Missense_Mutation"
                    for name in names
                ],
                "Protein_position": [f"{name[3:-1]}/{length}" for name in names],
                "HGVSp_Short": names,
            }
        )
    )


@pytest.fixture
def keap1():
    return _gene_maf("KEAP1", 624, KEAP1_CHANGES)


@pytest.fixture
def tp53():
    return _gene_maf("TP53", 393, TP53_CHANGES)


def _labels(plot, kind: str, ax=None) -> list:
    return [text for text in (ax or plot.ax_main).texts if text.get_gid() == kind]


def _names(plot, kind: str) -> list[str]:
    return [text.get_text() for text in _labels(plot, kind)]


def _box(patch_or_text):
    return patch_or_text.get_window_extent()


def _overlap(first, second) -> bool:
    return (
        first.x0 < second.x1
        and second.x0 < first.x1
        and first.y0 < second.y1
        and second.y0 < first.y1
    )


def _assert_hotspot_labels_are_clear(plot, ax=None):
    ax = ax or plot.ax_main
    ax.figure.canvas.draw()
    boxes = {text.get_text(): _box(text) for text in _labels(plot, "hotspot-label", ax)}
    for (name, box), (other_name, other) in itertools.combinations(boxes.items(), 2):
        assert not _overlap(box, other), f"{name} overlaps {other_name}"
    frame = ax.get_window_extent()
    for name, box in boxes.items():
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1, name
        assert frame.y0 <= box.y0 and box.y1 <= frame.y1, name


# --------------------------------------------------------------------------
# domains
# --------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Multiple refseq.IDs")
def test_keap1_drops_the_provisional_model_that_hides_btb():
    domains, _ = MAF.get_domain_info("KEAP1", 624)
    spans = [(d["Label"], d["Start"], d["End"]) for d in domains]
    assert spans[:2] == [("BTB", 67, 176), ("BACK", 184, 282)]
    assert [label for label, _, _ in spans[2:]] == ["Kelch"] * 6
    assert (spans[2][1], spans[-1][2]) == (327, 611)

    everything, _ = MAF.get_domain_info(
        "KEAP1", 624, drop_provisional_superfamilies=False
    )
    assert "PHA03098" in {d["Label"] for d in everything}


def _domain_csv(path, rows, columns=("Start", "End", "Label", "domain.anno", "pfam")):
    table = pd.DataFrame(rows, columns=list(columns))
    table.insert(0, "HGNC", "GENEX")
    table.insert(1, "refseq.ID", "NM_1")
    table.insert(2, "aa.length", 500)
    table.to_csv(path)
    return path


@pytest.mark.parametrize(
    ("rows", "kept"),
    [
        # Only provisional rows: all stay, also where they overlap each other.
        (
            [
                (1, 400, "PHA1", "x; Provisional", "Provisional"),
                (50, 90, "PRK2", "y; Provisional", "Provisional"),
            ],
            ["PHA1", "PRK2"],
        ),
        # Overlapping a curated domain; recognised by either column.
        (
            [
                (1, 400, "PHA1", "x", "Provisional"),
                (2, 401, "tgt", "y; Provisional; cl00409", "cl00409"),
                (50, 90, "BTB", "BTB; pfam00651", "pfam00651"),
            ],
            ["BTB"],
        ),
        # Beside a curated domain it hides nothing.
        (
            [
                (100, 400, "PHA1", "x; Provisional", "Provisional"),
                (50, 90, "BTB", "BTB; pfam00651", "pfam00651"),
            ],
            ["PHA1", "BTB"],
        ),
        # Curated domains stay, however wide.
        (
            [
                (1, 400, "COG1", "family", None),
                (50, 90, "BTB", "BTB; pfam00651", "pfam00651"),
            ],
            ["COG1", "BTB"],
        ),
    ],
)
def test_provisional_rows_are_dropped_only_over_curated_ones(tmp_path, rows, kept):
    path = _domain_csv(tmp_path / "domains.csv", rows)
    domains, _ = MAF.get_domain_info("GENEX", 500, path)
    assert [d["Label"] for d in domains] == kept


def test_domain_table_without_annotation_columns_still_works(tmp_path):
    path = _domain_csv(
        tmp_path / "domains.csv", [(1, 400, "A")], columns=("Start", "End", "Label")
    )
    assert MAF.get_domain_info("GENEX", 500, path)[0] == [
        {"Start": 1, "End": 400, "Label": "A"}
    ]


def test_wider_domains_are_drawn_below_narrower_ones():
    domains = [
        {"Start": 50, "End": 90, "Label": "narrow"},
        {"Start": 1, "End": 300, "Label": "wide"},
        {"Start": 40, "End": 200, "Label": "middle"},
        {"Start": None, "End": 200, "Label": "unplaced"},
    ]
    plot = LollipopPlot("GENEX", 400, domains, []).plot()
    assert [patch.get_width() for patch in plot.ax_main.patches] == [299, 160, 40]
    legend = plot.get_legend_manager().legend_dict["Domains"]
    assert list(legend) == ["narrow", "wide", "middle"], "legend keeps the given order"


def test_domain_names_are_inside_their_visible_box(keap1):
    with pytest.warns(UserWarning, match="Multiple refseq"):
        plot = keap1.plot.lollipop("KEAP1").plot()
    assert sorted(_names(plot, "domain-label")) == ["BACK", "BTB"] + ["Kelch"] * 6
    boxes = [_box(patch) for patch in plot.ax_main.patches]
    for text in _labels(plot, "domain-label"):
        label = _box(text)
        around = [
            box
            for box in boxes
            if box.x0 <= label.x0
            and label.x1 <= box.x1
            and box.y0 <= label.y0
            and label.y1 <= box.y1
        ]
        assert len(around) == 1, text.get_text()


def test_domain_name_avoids_the_part_hidden_by_a_narrower_domain():
    domains = [
        {"Start": 100, "End": 400, "Label": "WIDE"},
        {"Start": 120, "End": 250, "Label": "TOP"},
    ]
    plot = LollipopPlot("GENEX", 500, domains, []).plot()
    positions = {
        t.get_text(): t.get_position()[0] for t in _labels(plot, "domain-label")
    }
    assert positions == {"WIDE": 325, "TOP": 185}


def test_domain_name_is_skipped_when_the_box_is_too_narrow():
    domains = [
        {"Start": 10, "End": 14, "Label": "NARROW"},
        {"Start": 100, "End": 400, "Label": "WIDE"},
    ]
    plot = LollipopPlot("GENEX", 500, domains, []).plot()
    assert _names(plot, "domain-label") == ["WIDE"]
    assert "NARROW" in plot.get_legend_manager().legend_dict["Domains"]


def test_domain_names_use_the_label_map_and_can_be_turned_off():
    domains = [{"Start": 100, "End": 400, "Label": "P53"}]
    renamed = LollipopPlot("G", 500, domains, [], domain_label_map={"P53": "DBD"})
    assert _names(renamed.plot(), "domain-label") == ["DBD"]
    assert not _names(renamed.plot(label_domains=False), "domain-label")
    off = LollipopPlot("G", 500, domains, [], label_domains=False)
    assert not _names(off.plot(), "domain-label")


@pytest.mark.parametrize(
    ("fill", "ink"),
    [
        ("#A1D99B", "#111827"),
        ("#D9D9D9", "#111827"),
        ("#FFFFFF", "#111827"),
        ("#3182BD", "#FFFFFF"),
        ("#636363", "#FFFFFF"),
        ("#000000", "#FFFFFF"),
    ],
)
def test_text_colour_contrasts_with_the_box(fill, ink):
    assert _readable_ink(fill) == ink


@pytest.mark.parametrize(
    ("covers", "span"),
    [
        ([], (0, 100)),
        ([(10, 40)], (40, 100)),
        ([(60, 120), (-5, 10)], (10, 60)),
        ([(20, 80), (30, 40)], (0, 20)),
        ([(0, 100)], (0, 0)),
    ],
)
def test_widest_uncovered_span(covers, span):
    assert _widest_uncovered_span(0, 100, covers) == span


# --------------------------------------------------------------------------
# protein change of each lollipop
# --------------------------------------------------------------------------


def test_most_frequent_protein_change_is_kept():
    maf = _gene_maf("GENEX", 100, {"p.A50T": 1, "p.A50V": 2, "p.C70Y": 1, "p.C70F": 1})
    _, mutations = maf.get_protein_info("GENEX")
    assert mutations == [
        {
            "position": 50,
            "type": "Missense_Mutation",
            "count": 3,
            "HGVSp_Short": "p.A50V",
        },
        {
            "position": 70,
            "type": "Missense_Mutation",
            "count": 2,
            "HGVSp_Short": "p.C70F",
        },
    ]


@pytest.mark.parametrize("blank", [None, "", ".", "p.?", float("nan")])
def test_blank_protein_changes_give_no_label(blank):
    maf = _gene_maf("GENEX", 100, {"p.A50T": 1})
    maf["HGVSp_Short"] = pd.Series([blank], index=maf.index, dtype=object)
    _, mutations = maf.get_protein_info("GENEX")
    assert mutations[0].get("HGVSp_Short") is None


# --------------------------------------------------------------------------
# hotspot labels
# --------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Multiple refseq.IDs")
@pytest.mark.parametrize("figsize", [(15, 5), (8, 4), (6, 3)])
@pytest.mark.parametrize(
    ("gene", "length", "changes"),
    [("KEAP1", 624, KEAP1_CHANGES), ("TP53", 393, TP53_CHANGES)],
)
def test_hotspot_labels_never_collide(gene, length, changes, figsize):
    maf = _gene_maf(gene, length, changes)
    plot = maf.plot.lollipop(gene, config={"figsize": figsize}).plot()
    assert _names(plot, "hotspot-label") == list(changes)
    assert plot.summary()["hotspot_labels"] == list(changes)
    _assert_hotspot_labels_are_clear(plot)


def _cluster(size: int, count: int = 5) -> list[dict]:
    return [
        {
            "position": 200 + number,
            "type": "Missense_Mutation",
            "count": count,
            "HGVSp_Short": f"p.R{200 + number}H",
        }
        for number in range(size)
    ]


def test_crowded_labels_get_leader_lines():
    plot = LollipopPlot("GENEX", 400, [], _cluster(6), label_top_n=6).plot()
    assert len(plot.hotspot_labels) == 6
    _assert_hotspot_labels_are_clear(plot)
    leaders = [t for t in plot.ax_main.texts if getattr(t, "arrow_patch", None)]
    assert leaders


def test_labels_without_room_are_reported_instead_of_overlapping():
    plot = LollipopPlot(
        "GENEX", 400, [], _cluster(80), label_top_n=80, config={"figsize": (4, 2)}
    ).plot()
    assert 0 < len(plot.hotspot_labels) < 80
    _assert_hotspot_labels_are_clear(plot)
    assert any("no room for hotspot label" in w for w in plot.summary()["warnings"])


def test_most_mutated_positions_are_labelled_first(tp53, recwarn):
    lollipop = tp53.plot.lollipop("TP53", label_top_n=3)
    assert _names(lollipop.plot(), "hotspot-label") == ["p.R175H", "p.R248Q", "p.G245S"]


@pytest.mark.parametrize("disabled", [0, False])
def test_hotspot_labels_can_be_turned_off(tp53, disabled, recwarn):
    for plot in (
        tp53.plot.lollipop("TP53", label_top_n=disabled).plot(),
        tp53.plot.lollipop("TP53", config={"label_top_n": disabled}).plot(),
        tp53.plot.lollipop("TP53").plot(label_top_n=disabled),
    ):
        assert not _names(plot, "hotspot-label")
        assert plot.summary()["hotspot_labels"] == []


def test_true_means_the_default_number():
    plot = LollipopPlot("GENEX", 400, [], _cluster(8), label_top_n=True).plot()
    assert len(plot.hotspot_labels) == 5


@pytest.mark.parametrize("invalid", [-1, 2.5, "5"])
def test_invalid_label_top_n_raises(invalid):
    with pytest.raises(ValueError, match="label_top_n=5"):
        LollipopPlot("GENEX", 400, [], [], label_top_n=invalid)


def test_maf_without_protein_changes_draws_without_hotspot_labels(tp53, recwarn):
    maf = MAF(pd.DataFrame(tp53).drop(columns="HGVSp_Short"))
    _, mutations = maf.get_protein_info("TP53")
    assert all(mutation.get("HGVSp_Short") is None for mutation in mutations)
    plot = maf.plot.lollipop("TP53").plot()
    assert not _names(plot, "hotspot-label")
    assert plot.summary()["n_mutations_shown"] == 8


def test_multi_cohort_labels_every_panel():
    domains = [{"Start": 100, "End": 300, "Label": "P53"}]
    cohorts = {name: (400, _cluster(3), domains, "NM_1") for name in ("A", "B")}
    plot = LollipopPlot.plot_multi_cohort("TP53", cohorts)
    panels = [ax for ax in plot.fig.axes if ax is not plot.ax_legend]
    assert len(panels) == 2
    for ax in panels:
        assert len(_labels(plot, "hotspot-label", ax)) == 3
        assert len(_labels(plot, "domain-label", ax)) == 1
        _assert_hotspot_labels_are_clear(plot, ax)


def test_segments_cross_boxes():
    box = [(10, 10, 20, 20)]
    segments = [(0, 15, 30, 15), (15, 0, 15, 30), (0, 0, 9, 9), (0, 25, 30, 25)]
    assert _segments_cross(segments, box)[:, 0].tolist() == [True, True, False, False]
