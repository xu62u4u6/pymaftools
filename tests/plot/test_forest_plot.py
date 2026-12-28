"""Confidence intervals, inputs and labels of the cohort forest plot."""

import inspect
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.plot.MafPlot import MafPlot
from pymaftools.plot.summary import figure_summary
from pymaftools.plot.wes import plot_cohort_comparison_forest, plot_forest

SAMPLES = [f"s{i}" for i in range(40)]
FIRST = {"UP": 30, "DOWN": 5, "FLAT": 10, "ONLY_ALPHA": 12}
SECOND = {"UP": 5, "DOWN": 30, "FLAT": 11, "ONLY_BETA": 12}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _maf(gene_counts, prefix=""):
    rows = [
        (gene, f"{prefix}{sample}", "Missense_Mutation")
        for gene, count in gene_counts.items()
        for sample in SAMPLES[:count]
    ]
    return MAF(
        pd.DataFrame(
            rows, columns=["Hugo_Symbol", "sample_ID", "Variant_Classification"]
        )
    )


def _compared(first=FIRST, second=SECOND):
    return _maf(first).compare_cohorts(
        _maf(second),
        cohort1_name="Alpha",
        cohort2_name="Beta",
        cohort1_samples=SAMPLES,
        cohort2_samples=SAMPLES,
    )


def _enriched(**options):
    samples = [f"{group}{s}" for group in ("a", "b") for s in SAMPLES]
    events = pd.concat([_maf(FIRST, "a"), _maf(SECOND, "b")], ignore_index=True)
    groups = pd.DataFrame({"group": ["Alpha"] * 40 + ["Beta"] * 40}, index=samples)
    table = MAF(events).to_pivot_table(samples=samples).add_sample_metadata(groups)
    return table.mutation_enrichment_test("group", "Alpha", "Beta", **options)


def _intervals(ax):
    """``{gene: (x start, x end)}`` of the horizontal bars."""
    genes = [label.get_text() for label in ax.get_yticklabels()]
    bars = [c for c in ax.collections if hasattr(c, "get_segments")]
    return {
        genes[int(segment[0][1])]: (segment[0][0], segment[1][0])
        for bar in bars
        for segment in bar.get_segments()
    }


def _assert_same_intervals(actual, expected):
    """Compare ``{gene: (start, end)}`` key by key; approx per tuple."""
    assert actual.keys() == expected.keys()
    for gene, interval in expected.items():
        assert actual[gene] == pytest.approx(interval), gene


def test_enrichment_result_goes_straight_into_the_forest_plot():
    result = _enriched()
    assert "gene" not in result.columns
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # pyparsing 3.3 raises PyparsingDeprecationWarning (a UserWarning and a
        # DeprecationWarning) from matplotlib's mathtext on minimum deps; it is
        # not a pymaftools warning, so ignore deprecations from third parties.
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        fig = plot_forest(result)
    summary = figure_summary(fig)
    assert set(summary["genes"]) == set(FIRST) | set(SECOND)
    assert summary["cohorts"] == [{"name": "Alpha", "n": 40}, {"name": "Beta", "n": 40}]
    labels = [text.get_text() for text in fig.axes[0].texts]
    assert labels == [
        "\u2190 higher in Beta (n=40)",
        "higher in Alpha (n=40) \u2192",
    ]
    # Lowest FDR first, although the table itself is in gene order.
    fdr = result["adjusted_p_value"]
    assert fdr[summary["genes"]].is_monotonic_increasing


def test_untested_genes_are_left_out():
    result = _enriched(minimum_mutations=20)
    assert not result.loc["ONLY_ALPHA", "tested"]
    summary = plot_forest(result).pymaftools_summary
    assert set(summary["genes"]) == {"UP", "DOWN", "FLAT"}


def test_both_sources_draw_the_same_finite_intervals():
    from_maf = _intervals(plot_forest(_compared()).axes[0])
    from_table = _intervals(plot_forest(_enriched()).axes[0])
    for gene in ("UP", "DOWN", "FLAT"):
        assert from_maf[gene] == pytest.approx(from_table[gene])


def test_bars_span_the_confidence_interval():
    result = _compared()
    ax = plot_forest(result).axes[0]
    drawn = _intervals(ax)
    table = result.set_index("gene")
    for gene in ("UP", "DOWN", "FLAT"):
        assert drawn[gene] == pytest.approx(
            tuple(table.loc[gene, ["ci_low", "ci_high"]])
        )
    # Infinite and zero ratios: from the finite limit to the capped marker.
    low, high = ax.get_xlim()
    assert table.loc["ONLY_ALPHA", "odds_ratio"] == np.inf
    start, end = drawn["ONLY_ALPHA"]
    assert start == pytest.approx(table.loc["ONLY_ALPHA", "ci_low"])
    assert start < end <= high
    start, end = drawn["ONLY_BETA"]
    assert end == pytest.approx(table.loc["ONLY_BETA", "ci_high"])
    assert low <= start < end


def test_missing_intervals_are_computed_from_counts():
    result = _compared()
    expected = _intervals(plot_forest(result).axes[0])
    bare = result.drop(columns=["ci_low", "ci_high"])
    _assert_same_intervals(_intervals(plot_forest(bare).axes[0]), expected)


def test_without_intervals_or_counts_the_summary_says_so():
    bare = _compared()[["gene", "odds_ratio", "adjusted_p_value"]]
    fig = plot_forest(bare)
    assert fig.pymaftools_summary["ci_drawn"] is False
    assert "CI" not in fig.axes[0].get_xlabel()
    assert any("no confidence intervals" in w for w in figure_summary(fig)["warnings"])


def test_interval_past_the_axis_ends_in_an_arrow():
    result = _compared({"SPARSE": 2, "FLAT": 10}, {"SPARSE": 1, "FLAT": 10})
    result.loc[result["gene"].eq("SPARSE"), "ci_high"] = 1e6
    fig = plot_forest(result)
    ax = fig.axes[0]
    assert ax.get_xlim()[1] < 1e3
    assert fig.pymaftools_summary["n_ci_past_axis"] == 1
    keys = [
        t.get_text()
        for child in ax.get_children()
        if isinstance(child, matplotlib.legend.Legend)
        for t in child.get_texts()
    ]
    assert "CI continues past the axis" in keys


def test_confidence_level_of_the_table_is_shown():
    ax = plot_forest(_enriched(confidence_level=0.9)).axes[0]
    assert "90% CI" in ax.get_xlabel()


def test_alpha_separates_filled_from_hollow_markers():
    result = _compared()
    strict = plot_forest(result, alpha=1e-6).pymaftools_summary
    default = plot_forest(result).pymaftools_summary
    fdr = result.set_index("gene")["adjusted_p_value"]
    assert set(default["significant_genes"]) == set(fdr.index[fdr < 0.05])
    assert "FLAT" not in default["significant_genes"]
    assert strict["n_significant"] == (fdr < 1e-6).sum() < default["n_significant"]
    with pytest.raises(ValueError, match="alpha"):
        plot_forest(result, alpha=5)

    fig = plot_forest(result)
    faces = np.vstack(
        [c.get_facecolors() for c in fig.axes[0].collections if len(c.get_offsets())]
    )
    hollow = (faces[:, :3] == 1).all(axis=1).sum()
    assert hollow == len(result) - default["n_significant"]


def test_gene_symbols_are_italic_and_title_is_replaceable():
    ax = plot_forest(_compared(), title="LUAD versus LUSC").axes[0]
    assert {label.get_fontstyle() for label in ax.get_yticklabels()} == {"italic"}
    assert ax.get_title() == "LUAD versus LUSC"


def test_draws_on_a_given_axes():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    returned = _maf(FIRST).plot.forest(_compared(), ax=axes[1])
    assert returned is axes[1]
    assert axes[1].pymaftools_summary["ci_drawn"]
    assert not axes[0].has_data()
    assert not hasattr(fig, "pymaftools_summary")


@pytest.mark.parametrize("gene_count", [1, 20, 60])
def test_labels_stay_inside_the_figure_and_apart(gene_count):
    first = {f"GENE{i}": 5 + i % 30 for i in range(gene_count)}
    second = {f"GENE{i}": 5 + (i * 7) % 30 for i in range(gene_count)}
    fig = plot_forest(_compared(first, second), top=gene_count)
    fig.draw_without_rendering()
    ax = fig.axes[0]
    boxes = [label.get_window_extent() for label in ax.get_yticklabels()]
    boxes.sort(key=lambda box: box.y0)
    assert all(low.y1 <= high.y0 for low, high in zip(boxes, boxes[1:]))
    x_labels = [text.get_window_extent() for text in ax.texts]
    assert len(x_labels) == 2
    ticks = [t.get_window_extent() for t in ax.get_xticklabels() if t.get_text()]
    assert max(box.y1 for box in x_labels) <= min(box.y0 for box in ticks)
    assert ax.xaxis.label.get_window_extent().y1 <= min(box.y0 for box in x_labels)
    for box in [*boxes, *x_labels, ax.xaxis.label.get_window_extent()]:
        assert box.x0 >= 0 and box.y0 >= 0
        assert box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1


def test_error_message_offers_the_enrichment_test_first():
    with pytest.raises(ValueError) as info:
        plot_cohort_comparison_forest(pd.DataFrame({"gene": ["A"]}))
    message = str(info.value)
    assert message.index("mutation_enrichment_test") < message.index("compare_cohorts")
    assert "cohort1_samples" in message


@pytest.mark.parametrize("method", [MafPlot.forest, MafPlot.compare_cohorts])
def test_accessor_signatures_are_explicit(method):
    kinds = {p.kind for p in inspect.signature(method).parameters.values()}
    assert inspect.Parameter.VAR_KEYWORD not in kinds
