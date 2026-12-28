"""Package-wide guardrails: rules every hardened module has to keep (issue #112).

Feature tests check one function. These checks sweep one rule over many
modules, because the same few mistakes kept coming back in new places:

1. text booleans, shuffled metadata and omitted arguments never change counts;
2. a misspelled column or option raises instead of being ignored;
3. dropped samples and silent events are announced, and a full sample list
   gives exact denominators;
4. loci on different chromosomes are never merged;
5. public plot signatures name their parameters, and statistics results go
   straight into their plot;
6. plots are not blank at any cohort size.

When a module is hardened, add a case here. ``KNOWN_GAPS`` lists rule 2
violations that are not fixed yet; each is a strict xfail, so fixing one fails
this suite until the case is moved to ``INVALID_OPTIONS``.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools import MAF, SampleManifest, load_example_maf, plot_forest
from pymaftools.cli import main as cli_main
from pymaftools.core.Cohort import Cohort
from pymaftools.core.CopyNumberVariationTable import CopyNumberVariationTable
from pymaftools.core.ExpressionTable import ExpressionTable
from pymaftools.core.MAF import repeated_variants
from pymaftools.core.PivotTable import PivotTable
from pymaftools.core.SignatureTable import SignatureTable
from pymaftools.core.SmallVariationTable import SmallVariationTable
from pymaftools.plot.CopyNumberVariationTablePlot import CopyNumberVariationTablePlot
from pymaftools.plot.ExpressionTablePlot import ExpressionTablePlot
from pymaftools.plot.LollipopPlot import LollipopPlot
from pymaftools.plot.MafPlot import MafPlot
from pymaftools.plot.OncoPlot import OncoPlot
from pymaftools.plot.PivotStatsPlot import PivotStatsPlot
from pymaftools.plot.SignatureTablePlot import SignatureTablePlot
from pymaftools.plot.SmallVariationTablePlot import SmallVariationTablePlot
from pymaftools.plot.summary import figure_summary


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@contextlib.contextmanager
def no_user_warnings():
    """Fail on a UserWarning, except third-party deprecations.

    Old pyparsing versions raise a warning that is both a UserWarning and a
    DeprecationWarning.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        yield


# --- shared tables ---------------------------------------------------------


def _groups(n_samples):
    return ["A" if i % 2 == 0 else "B" for i in range(n_samples)]


def _maf(events):
    """MAF from ``(gene, sample, class[, chromosome, position])`` rows."""
    rows = []
    for number, (gene, sample, variant_class, *locus) in enumerate(events):
        chromosome, position = locus or ("chr1", 1000 + 10 * number)
        rows.append(
            {
                "Hugo_Symbol": gene,
                "Chromosome": chromosome,
                "Start_Position": position,
                "End_Position": position,
                "Reference_Allele": "C",
                "Tumor_Seq_Allele1": "C",
                "Tumor_Seq_Allele2": "T",
                "Variant_Classification": variant_class,
                "Variant_Type": "SNP",
                "Tumor_Sample_Barcode": sample,
                "sample_ID": sample,
            }
        )
    return MAF(pd.DataFrame(rows))


def _mutation_table(n_samples=12, n_genes=6):
    rng = np.random.default_rng(1)
    classes = np.array(["Missense_Mutation", "Nonsense_Mutation"], dtype=object)
    cells = classes[rng.integers(0, 2, (n_genes, n_samples))]
    cells[rng.random((n_genes, n_samples)) > 0.4] = False
    cells[:, 0] = "Missense_Mutation"
    table = SmallVariationTable(
        cells,
        index=[f"G{i}" for i in range(n_genes)],
        columns=[f"S{i:03d}" for i in range(n_samples)],
    )
    table.sample_metadata["subtype"] = _groups(n_samples)
    table.sample_metadata["mutations_count"] = (
        table.to_binary_table().sum(axis=0).astype(int)
    )
    return table.add_freq()


def _expression_table(n_samples=12, n_genes=60):
    rng = np.random.default_rng(2)
    is_a = np.array(_groups(n_samples)) == "A"
    values = rng.normal(8, 0.5, (n_genes, n_samples))
    values[:8, is_a] += 3
    values[8:14, is_a] -= 3
    table = ExpressionTable(
        values,
        index=[f"G{i}" for i in range(n_genes)],
        columns=[f"S{i:03d}" for i in range(n_samples)],
    )
    table.sample_metadata["subtype"] = _groups(n_samples)
    return table


def _cnv_table(n_samples=12, bands=("1q21.3", "8p21.3", "9p21.3")):
    rng = np.random.default_rng(3)
    table = CopyNumberVariationTable(
        rng.normal(0, 0.5, (len(bands), n_samples)),
        index=[f"G{i}" for i in range(len(bands))],
        columns=[f"S{i:03d}" for i in range(n_samples)],
        value_scale="log2_ratio",
    )
    table.feature_metadata["cytoband"] = list(bands)
    table.sample_metadata["subtype"] = _groups(n_samples)
    return table


def _signature_table(n_samples=12):
    rng = np.random.default_rng(4)
    table = SignatureTable(
        rng.integers(1, 100, (4, n_samples)),
        index=["SBS1", "SBS2", "SBS5", "SBS13"],
        columns=[f"S{i:03d}" for i in range(n_samples)],
    )
    table.sample_metadata["subtype"] = _groups(n_samples)
    return table


# --- 1. dirty input --------------------------------------------------------

DIRTY_SAMPLES = ["S1", "S2", "S3", "S4"]


def _dirty_frame(false):
    return pd.DataFrame(
        [
            ["Missense_Mutation", false, false, false],
            [false, false, "Nonsense_Mutation", "Multi_Hit"],
        ],
        index=["CDKN2A", "TP53"],
        columns=DIRTY_SAMPLES,
        dtype=object,
    )


def _load_constructor(frame, tmp_path):
    with pytest.warns(UserWarning, match="text cell"):
        return SmallVariationTable(frame)


def _load_tsv(frame, tmp_path):
    frame.to_csv(tmp_path / "table.tsv", sep="\t")
    return SmallVariationTable.read_tsv(tmp_path / "table.tsv")


def _load_cohort(frame, tmp_path):
    cohort = Cohort("dirty")
    cohort.add_table(_load_constructor(frame, tmp_path), "mutations")
    return cohort.subset().mutations


@pytest.mark.parametrize("false", ["False", "FALSE", "false"])
@pytest.mark.parametrize("load", [_load_constructor, _load_tsv, _load_cohort])
def test_text_false_is_never_a_mutation(load, false, tmp_path):
    table = load(_dirty_frame(false), tmp_path)
    assert table.to_binary_table().sum(axis=1).tolist() == [1, 2]
    assert table.add_freq().feature_metadata["freq"].tolist() == [0.25, 0.5]


def test_cohort_gene_reads_text_false_as_wild_type():
    cohort = Cohort("dirty")
    cohort.add_table(PivotTable(_dirty_frame("FALSE")), "mutations")
    with pytest.warns(UserWarning, match="text cell"):
        row = cohort.gene("TP53")["mutations"]
    assert row.tolist() == [False, False, "Nonsense_Mutation", "Multi_Hit"]


def _annotate_table(metadata):
    table = SmallVariationTable(_dirty_frame(False))
    return table.add_sample_metadata(metadata).sample_metadata


def _annotate_cohort(metadata):
    cohort = Cohort("shuffled")
    cohort.add_table(SmallVariationTable(_dirty_frame(False)), "mutations")
    cohort.add_sample_metadata(metadata)
    pd.testing.assert_frame_equal(
        cohort.mutations.sample_metadata, cohort.sample_metadata
    )
    return cohort.sample_metadata


@pytest.mark.parametrize("annotate", [_annotate_table, _annotate_cohort])
def test_shuffled_metadata_is_matched_by_sample_id(annotate):
    metadata = pd.DataFrame({"age": [40, 10, 30, 20]}, index=["S4", "S1", "S3", "S2"])
    annotated = annotate(metadata)
    assert annotated.index.tolist() == DIRTY_SAMPLES
    assert annotated["age"].tolist() == [10, 20, 30, 40]


def test_cohort_aligns_a_table_with_another_sample_order():
    cohort = Cohort("shuffled")
    cohort.add_table(SmallVariationTable(_dirty_frame(False)), "mutations")
    cohort.add_table(SmallVariationTable(_dirty_frame(False).iloc[:, ::-1]), "other")
    pd.testing.assert_frame_equal(
        pd.DataFrame(cohort.other), pd.DataFrame(cohort.mutations)
    )


@pytest.mark.parametrize(
    "call", [lambda c: c.subset(), lambda c: c.subset(samples=None)]
)
def test_subset_without_samples_keeps_every_sample(call):
    table = SmallVariationTable(_dirty_frame(False))
    cohort = Cohort("all")
    cohort.add_table(table, "mutations")
    assert call(table).columns.tolist() == DIRTY_SAMPLES
    subset = call(cohort)
    assert list(subset.sample_IDs) == DIRTY_SAMPLES
    assert subset.mutations.to_binary_table().sum(axis=1).tolist() == [1, 2]


# --- 2. invalid options ----------------------------------------------------


def _oncoplot():
    return _mutation_table().plot.oncoplot(figsize=(6, 4)).main()


def _band_ratio(**options):
    return _cnv_table().plot.band_ratio(show=False, **options)


def _differential_expression(group_col="subtype", target="A", control="B", **options):
    table = _expression_table()
    return table.differential_expression(group_col, target, control, **options)


def _small_maf():
    return _maf([("G1", "S1", "Missense_Mutation"), ("G2", "S2", "Missense_Mutation")])


def _lollipop(**options):
    mutations = [{"position": 5, "type": "Missense_Mutation", "count": 2}]
    return LollipopPlot("G1", 100, [], mutations, **options).plot()


def _enrichment(group_col="subtype", group2="B", **options):
    return _mutation_table().mutation_enrichment_test(group_col, "A", group2, **options)


INVALID_OPTIONS = {
    "add_bar-column": lambda: _oncoplot().add_bar("typo"),
    "add_bar-color_by": lambda: _oncoplot().add_bar(color_by="typo"),
    "add_bar-scale": lambda: _oncoplot().add_bar(scale="typo"),
    "add_freq-column": lambda: _oncoplot().add_freq(["typo"]),
    "add_freq-style": lambda: _oncoplot().add_freq(style="typo"),
    # group_samples() checks its column and title_align when it is drawn.
    "group_samples-column": lambda: _oncoplot().group_samples("typo").render(),
    "group_samples-title_align": lambda: (
        _oncoplot().group_samples("subtype", title_align="typo").render()
    ),
    "group_samples-freq_style": lambda: _oncoplot().group_samples(
        "subtype", freq_style="typo"
    ),
    "group_samples-group_bar_side": lambda: _oncoplot().group_samples(
        "subtype", group_bar_side="typo"
    ),
    "band_ratio-mode": lambda: _band_ratio(mode="typo"),
    "band_ratio-group_col": lambda: _band_ratio(group_col="typo"),
    "band_ratio-cluster_id": lambda: _band_ratio(cluster_id="typo"),
    "band_ratio-subtype_order": lambda: _band_ratio(subtype_order=["typo"]),
    "differential_expression-column": lambda: _differential_expression("typo"),
    "differential_expression-group": lambda: _differential_expression(control="typo"),
    "differential_expression-method": lambda: _differential_expression(method="typo"),
    "differential_expression-scale": lambda: _differential_expression(
        data_scale="typo"
    ),
    "volcano-label_col": lambda: _differential_expression().plot.volcano(
        label_col="typo"
    ),
    "volcano-without-statistics": lambda: _expression_table().plot.volcano(),
    "compare_cohorts-min_mutated": lambda: _small_maf().compare_cohorts(
        _small_maf(), min_mutated=0
    ),
    "compare_cohorts-samples": lambda: _small_maf().compare_cohorts(
        _small_maf(), cohort1_samples=["typo"]
    ),
    "lollipop-gene": lambda: load_example_maf().plot.lollipop("typo"),
    "lollipop-label_top_n": lambda: _lollipop(label_top_n="typo"),
    "stacked_bar-group_col": lambda: _signature_table().plot.stacked_bar(
        group_col="typo"
    ),
    "stacked_bar-colormap": lambda: _signature_table().plot.stacked_bar(
        colormap="typo"
    ),
    "boxplot-group_col": lambda: _mutation_table().plot.boxplot(group_col="typo"),
    "enrichment-column": lambda: _enrichment("typo"),
    "enrichment-group": lambda: _enrichment(group2="typo"),
    "enrichment-method": lambda: _enrichment(method="typo"),
}

KNOWN_GAPS = {
    # The track is registered but never drawn.
    "add_bar-side": lambda: _oncoplot().add_bar(side="typo").render(),
    "add_freq-side": lambda: _oncoplot().add_freq(side="typo").render(),
    # The unknown group is left out although another one is valid.
    "band_ratio-partial-subtype_order": lambda: _band_ratio(
        subtype_order=["A", "typo"]
    ),
    # Unknown keys are stored and never read.
    "lollipop-config-key": lambda: _lollipop(config={"typo": 1}),
}


@pytest.mark.parametrize(
    "call",
    [
        *(pytest.param(call, id=name) for name, call in INVALID_OPTIONS.items()),
        *(
            pytest.param(
                call,
                id=name,
                marks=pytest.mark.xfail(
                    strict=True, reason="known gap: the typo is ignored"
                ),
            )
            for name, call in KNOWN_GAPS.items()
        ),
    ],
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_invalid_option_raises(call):
    with pytest.raises((ValueError, KeyError)) as error:
        call()
    # Raised about the option itself, not by a broken fixture.
    message = str(error.value)
    assert "typo" in message or "min_mutated" in message or "missing" in message


# --- 3. sample universe and silent events ----------------------------------

ALL_SAMPLES = [f"S{i:02d}" for i in range(12)]
"""S10 and S11 have no events; S09 has a Silent one only."""


@pytest.fixture
def canonical_maf():
    return _maf(
        [
            *(("G1", f"S{i:02d}", "Missense_Mutation") for i in range(6)),
            *(("G2", f"S{i:02d}", "Nonsense_Mutation") for i in range(4, 9)),
            ("G2", "S09", "Silent"),
        ]
    )


def test_silent_events_are_announced(canonical_maf):
    with pytest.warns(UserWarning, match="Silent"):
        canonical_maf.to_gene_table(samples=ALL_SAMPLES)
    with pytest.warns(UserWarning, match="Silent"):
        canonical_maf.compare_cohorts(
            canonical_maf, cohort1_samples=ALL_SAMPLES, cohort2_samples=ALL_SAMPLES
        )


def test_shrunken_sample_universe_is_announced(canonical_maf, tmp_path, capsys):
    coding = canonical_maf.filter_maf(MAF.nonsynonymous_types)
    with pytest.warns(UserWarning, match="without cohort1_samples and cohort2_samples"):
        coding.compare_cohorts(coding)

    # to_gene_table() can only know about the missing samples from a manifest.
    coding.sample_manifest = SampleManifest(
        pd.DataFrame({"patient_id": ALL_SAMPLES, "eligible": True}, index=ALL_SAMPLES)
    )
    with pytest.warns(UserWarning, match="3 eligible sample"):
        coding.to_gene_table()

    path = tmp_path / "cohort.maf"
    pd.DataFrame(canonical_maf).to_csv(path, sep="\t", index=False)
    cli_main(["interactions", str(path), "--json"])
    record = json.loads(capsys.readouterr().out)
    assert record["n_units_tested"] == 9
    assert any("--samples" in message for message in record["python_warnings"])


def test_full_sample_list_gives_exact_denominators(canonical_maf, tmp_path, capsys):
    coding = canonical_maf.filter_maf(MAF.nonsynonymous_types)
    with no_user_warnings():
        table = coding.to_gene_table(samples=ALL_SAMPLES)
        interactions = table.plot.somatic_interactions_stats()
        comparison = coding.compare_cohorts(
            coding, cohort1_samples=ALL_SAMPLES, cohort2_samples=ALL_SAMPLES
        ).set_index("gene")

    assert table.columns.tolist() == ALL_SAMPLES
    assert table.add_freq().feature_metadata["freq"].to_dict() == {
        "G1": 6 / 12,
        "G2": 5 / 12,
    }
    (pair,) = interactions.to_dict("records")
    assert pair["jointly_observed"] == 12
    assert pair["both_mutated"] == 2
    assert pair["neither_mutated"] == 3
    assert comparison["Cohort1_denominator"].tolist() == [12, 12]
    assert comparison["Cohort1_freq"].to_dict() == {"G1": 6 / 12, "G2": 5 / 12}

    maf_path, samples_path = tmp_path / "cohort.maf", tmp_path / "samples.txt"
    pd.DataFrame(canonical_maf).to_csv(maf_path, sep="\t", index=False)
    samples_path.write_text("\n".join(ALL_SAMPLES))
    arguments = [str(maf_path), "--samples", str(samples_path), "--json"]
    cli_main(["interactions", *arguments])
    record = json.loads(capsys.readouterr().out)
    assert record["n_units_tested"] == 12
    assert record["records"][0]["neither_mutated"] == 3


# --- 4. loci on different chromosomes --------------------------------------


@pytest.mark.parametrize("mode", ["gain", "loss", "both"])
def test_same_band_name_on_other_chromosomes_stays_separate(mode):
    genome_order = ["1q21.3", "2p21", "8p21.3", "9p21.3", "10q21.3", "Xq21.3"]
    # The altered share differs by band, so merged or reordered rows show up.
    altered = {band: number for number, band in enumerate(genome_order)}
    shuffled = ["Xq21.3", "9p21.3", "10q21.3", "1q21.3", "8p21.3", "2p21"]
    sign = -1.0 if mode == "loss" else 1.0
    values = [[sign * (i < altered[band]) for i in range(10)] for band in shuffled]
    table = CopyNumberVariationTable(
        values,
        index=[f"G{i}" for i in range(6)],
        columns=[f"S{i}" for i in range(10)],
        value_scale="log2_ratio",
    )
    table.feature_metadata["cytoband"] = shuffled
    table.sample_metadata["subtype"] = "A"

    result = table.plot.band_ratio(mode=mode, threshold=0.3, show=False)
    if mode == "both":
        assert (result["loss"]["A"] == 0).all()
        result = result["gain"]
    assert result.index.tolist() == genome_order
    np.testing.assert_allclose(result["A"], [0, 0.1, 0.2, 0.3, 0.4, 0.5])


def test_same_position_on_other_chromosomes_is_another_variant(tmp_path):
    event = ("G1", "S1", "Missense_Mutation")
    maf = _maf(
        [
            (*event, "chr1", 500),
            (*event, "chr2", 500),
            (*event, "chrX", 500),
            (*event, "chr1", 500),  # the only real duplicate
        ]
    )
    assert repeated_variants(maf).sum() == 1
    assert maf.mutations_count.to_dict() == {"S1": 3}

    path = tmp_path / "events.maf"
    pd.DataFrame(maf).to_csv(path, sep="\t", index=False)
    kept = MAF.read_maf(path, deduplicate=True)
    assert sorted(kept["Chromosome"]) == ["chr1", "chr2", "chrX"]
    assert kept.ingest_report.dropped_duplicate_rows == 1


# --- 5. signatures and statistics -> plot ----------------------------------


def _hides_parameters(function):
    """Whether the signature is only ``(*args, **kwargs)`` or part of it."""
    parameters = list(inspect.signature(function).parameters.values())[1:]
    return bool(parameters) and all(
        parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        for parameter in parameters
    )


@pytest.mark.parametrize(
    "function, parameters",
    [
        (CopyNumberVariationTablePlot.band_ratio, {"mode", "threshold", "group_col"}),
        (MafPlot.forest, {"compare_result", "top", "alpha", "ax"}),
        (MafPlot.compare_cohorts, {"cohort1_samples", "cohort2_samples"}),
        (OncoPlot.add_bar, {"bar_col", "side", "color_by", "label"}),
        (OncoPlot.add_freq, {"freq_columns", "side", "style"}),
        (OncoPlot.group_samples, {"by", "freq", "freq_style", "show_n"}),
        (ExpressionTablePlot.volcano, {"padj", "log2fc", "top_n", "label_col"}),
        (SignatureTablePlot.stacked_bar, {"normalize", "group_col", "colormap"}),
        (PivotStatsPlot.boxplot, {"group_col", "test_col", "test"}),
        # Enable once #110 (T4) is merged:
        # (MafPlot.vaf, {"vaf_col", "ax"}),
        # (MafPlot.titv, {"ax"}),
        # (MAF.calculate_tmb_audit, {"sample_manifest"}),
    ],
    ids=lambda value: getattr(value, "__qualname__", ""),
)
def test_plot_signature_names_its_parameters(function, parameters):
    assert not _hides_parameters(function)
    assert parameters <= set(inspect.signature(function).parameters)


BARE_SIGNATURES = {
    # Forwards to BasePlot.save, which names them.
    "save",
    # Not hardened yet; delete titv and vaf once #110 (T4) is merged.
    "titv",
    "vaf",
    "rainfall",
    "sample_burden",
    "mutation_composition",
    "snv_spectrum",
    "gene_recurrence",
    "top_genes",
}


@pytest.mark.parametrize(
    "accessor",
    [
        MafPlot,
        OncoPlot,
        PivotStatsPlot,
        SmallVariationTablePlot,
        CopyNumberVariationTablePlot,
        ExpressionTablePlot,
        SignatureTablePlot,
    ],
)
def test_no_new_plot_method_hides_its_parameters(accessor):
    bare = {
        name
        for name, function in inspect.getmembers(accessor, inspect.isfunction)
        if not name.startswith("_") and _hides_parameters(function)
    }
    assert bare <= BARE_SIGNATURES


def test_enrichment_result_goes_straight_into_the_forest_plot():
    table = _mutation_table(n_samples=40)
    with no_user_warnings():
        result = table.mutation_enrichment_test("subtype", "A", "B")
        figure = plot_forest(result)
    assert figure_summary(figure)["n_empty_axes"] == 0


def test_cohort_comparison_goes_straight_into_the_forest_plot(canonical_maf):
    coding = canonical_maf.filter_maf(MAF.nonsynonymous_types)
    with no_user_warnings():
        result = coding.compare_cohorts(
            coding, cohort1_samples=ALL_SAMPLES, cohort2_samples=ALL_SAMPLES
        )
        figure = coding.plot.forest(result)
    assert figure_summary(figure)["n_empty_axes"] == 0


def test_differential_expression_goes_straight_into_the_volcano_plot():
    table = _expression_table()
    with no_user_warnings():
        table.differential_expression("subtype", target="A", control="B")
        plot = table.plot
        plot.volcano()
    summary = plot.summary()
    assert (summary["n_up"], summary["n_down"]) == (8, 6)


# --- 6. plots are not blank ------------------------------------------------


def _draw_oncoplot(size):
    plot = _mutation_table(size).plot.oncoplot(figsize=(8, 5))
    return plot.main().add_freq().add_bar("mutations_count").render().fig


def _draw_lollipop(size):
    mutations = [
        {"position": 1 + 3 * i, "type": "Missense_Mutation", "count": 1 + i % 5}
        for i in range(size)
    ]
    domains = [{"Label": "Kinase", "aa.start": 10, "aa.end": 200}]
    return LollipopPlot("G1", 3 * size + 200, domains, mutations).plot().fig


def _draw_forest(size):
    result = _mutation_table(size).mutation_enrichment_test(
        "subtype", "A", "B", minimum_mutations=1
    )
    return plot_forest(result)


def _draw_band_ratio(size):
    plot = _cnv_table(size).plot
    plot.band_ratio(mode="both", show=False)
    return plot.fig


def _draw_volcano(size):
    table = _expression_table(size)
    table.differential_expression("subtype", target="A", control="B")
    return table.plot.volcano().figure


def _draw_stacked_bar(size):
    return _signature_table(size).plot.stacked_bar(figsize=(10, 4)).figure


def _draw_boxplot(size):
    return _mutation_table(size).plot.boxplot(figsize=(6, 4)).figure


def _coloured_fraction(figure):
    """Share of pixels that are not (nearly) white in the rendered PNG."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=60, facecolor="white")
    buffer.seek(0)
    pixels = plt.imread(buffer)[..., :3]
    return float((pixels < 0.97).any(axis=-1).mean())


# An empty pair of axes covers about 1% of the page.
MINIMUM_COLOURED_FRACTION = 0.02


def test_blank_check_rejects_empty_axes():
    figure, _ = plt.subplots(figsize=(6, 4))
    assert _coloured_fraction(figure) < MINIMUM_COLOURED_FRACTION
    assert figure_summary(figure)["n_empty_axes"] == 1


@pytest.mark.parametrize("size", [6, 40, 320])
@pytest.mark.parametrize(
    "draw",
    [
        _draw_oncoplot,
        _draw_lollipop,
        _draw_forest,
        _draw_band_ratio,
        _draw_volcano,
        _draw_stacked_bar,
        _draw_boxplot,
        # Enable once #110 (T4) is merged: _draw_vaf (MafPlot.vaf) and
        # _draw_titv (MafPlot.titv).
    ],
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_plot_is_not_blank(draw, size):
    figure = draw(size)
    assert _coloured_fraction(figure) > MINIMUM_COLOURED_FRACTION
    summary = figure_summary(figure)
    assert summary["n_axes"] > 0
    assert summary["n_empty_axes"] == 0
    assert any(axes["has_data"] for axes in summary["axes"])
