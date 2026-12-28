"""CNV cytoband frequency: locus grouping, denominators, value scale and API (#107)."""

import inspect
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pymaftools.core.CopyNumberVariationTable import CopyNumberVariationTable
from pymaftools.core.ObservationMask import ObservationMask
from pymaftools.provenance import get_provenance

SAMPLES = ["s1", "s2", "s3", "s4"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _table(rows, value_scale="log2_ratio", cytoband_col="cytoband"):
    """Build a 4-sample table (groups A, A, B, B) from ``{cytoband: values}``."""
    cnv = CopyNumberVariationTable(
        pd.DataFrame(
            list(rows.values()),
            index=[f"g{i}" for i in range(len(rows))],
            columns=SAMPLES,
            dtype=float,
        ),
        value_scale=value_scale,
    )
    cnv.feature_metadata[cytoband_col] = list(rows)
    cnv.sample_metadata["subtype"] = ["A", "A", "B", "B"]
    return cnv


def test_same_subband_on_different_chromosomes_stays_separate():
    # 1q21.3, 8p21.3 and 9p21.3 used to be averaged into one "21.3" row.
    cnv = _table(
        {
            "9p21.3": [-1, -1, -1, 0],
            "1q21.3": [1, 1, 0, 0],
            "8p21.3": [0, 0, 0, 0],
        }
    )
    loss = cnv.plot.band_ratio(mode="loss", threshold=0.3, show=False)

    assert list(loss.index) == ["1q21.3", "8p21.3", "9p21.3"]
    assert loss.loc["9p21.3"].tolist() == [1.0, 0.5]
    assert loss.loc["1q21.3"].tolist() == [0.0, 0.0]


def test_separate_chromosome_arm_band_columns_are_combined():
    cnv = _table({"9p21.3": [-1] * 4, "1q21.3": [0] * 4, "1q21": [0] * 4})
    del cnv.feature_metadata["cytoband"]
    cnv.feature_metadata["Chromosome"] = ["chr9", "1", "1"]
    cnv.feature_metadata["Arm"] = ["p", "q", "q"]
    cnv.feature_metadata["Band"] = [21.3, 21.3, 21.0]  # floats after a TSV round trip

    loss = cnv.plot.band_ratio(mode="loss", show=False)

    assert list(loss.index) == ["1q21", "1q21.3", "9p21.3"]
    assert loss.loc["9p21.3", "A"] == 1.0


def test_rows_follow_the_genome_not_the_alphabet():
    genome = ["1p36.11", "1q21.3", "2p11", "2p13.1", "2q11", "11q13.3", "22q11"]
    genome += ["Xp11", "Xq28", "Yq11"]
    cnv = _table({band: [0] * 4 for band in sorted(genome, reverse=True)})

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        freq = cnv.plot.band_ratio(show=False)

    assert list(freq.index) == genome


def test_bare_band_is_rejected_as_ambiguous():
    cnv = _table({"21.3": [1] * 4}, cytoband_col="Band")
    with pytest.raises(ValueError, match="bare Band is ambiguous"):
        cnv.plot.band_ratio(show=False)


def test_tcga_style_table_uses_loci_from_the_index():
    cnv = _table({"chr9p21.3": [-1] * 4, "chr1q21.3": [0] * 4})
    cnv = cnv.rename(index=dict(zip(cnv.index, cnv.feature_metadata["cytoband"])))
    cnv.feature_metadata = pd.DataFrame(index=cnv.index)

    assert list(cnv.plot.band_ratio(show=False).index) == ["1q21.3", "9p21.3"]


def test_annotate_cytobands_parses_prefixed_and_plain_labels():
    cnv = _table({"9p21.3": [0] * 4, "chr1p36.11": [0] * 4, "chrXq28": [0] * 4})
    annotated = cnv.annotate_cytobands()

    metadata = annotated.feature_metadata
    assert metadata["Chromosome"].tolist() == ["9", "1", "X"]
    assert metadata["Arm"].tolist() == ["p", "p", "q"]
    assert metadata["Band"].tolist() == ["21.3", "36.11", "28"]
    assert annotated.value_scale == "log2_ratio"
    assert "Chromosome" not in cnv.feature_metadata  # input untouched
    assert list(annotated.sort_by_chromosome().index) == ["g1", "g0", "g2"]


def test_annotate_cytobands_reports_bad_input():
    cnv = _table({"9p21.3": [0] * 4, "unknown": [0] * 4})
    with pytest.warns(UserWarning, match="1 of 2 cytobands could not be parsed"):
        annotated = cnv.annotate_cytobands()
    assert annotated.feature_metadata["Chromosome"].isna().tolist() == [False, True]

    with pytest.raises(ValueError, match="available columns"):
        cnv.annotate_cytobands("nope")
    cnv.feature_metadata["cytoband"] = "21.3"
    with pytest.raises(ValueError, match="full cytoband"):
        cnv.annotate_cytobands()


def test_read_gistic_gene_level_accepts_chr_prefix(tmp_path):
    path = tmp_path / "all_data_by_genes.txt"
    pd.DataFrame(
        {
            "Gene Symbol": ["CDKN2A", "MCL1"],
            "Gene ID": [1, 2],
            "Cytoband": ["chr9p21.3", "1q21.3"],
            "P1_T": [-1.0, 0.0],
        }
    ).to_csv(path, sep="\t", index=False)

    table = CopyNumberVariationTable.read_gistic_gene_level(path)

    assert table.feature_metadata["Chromosome"].tolist() == ["9", "1"]
    assert table.feature_metadata["Band"].tolist() == ["21.3", "21.3"]
    assert table.feature_metadata["Band_numeric"].tolist() == [21.3, 21.3]


def test_features_without_cytoband_are_reported():
    cnv = _table({"9p21.3": [0] * 4, "unknown": [0] * 4})
    with pytest.warns(UserWarning, match="leaves out 1 of 2 features"):
        freq = cnv.plot.band_ratio(show=False)
    assert list(freq.index) == ["9p21.3"]


def test_absolute_copy_number_is_rejected_and_the_suggested_fix_works():
    cnv = _table({"9p21.3": [2, 2, 1, 0]}, value_scale="absolute_cn")
    with pytest.raises(ValueError, match="log2") as error:
        cnv.plot.band_ratio(show=False)
    assert "np.log2((table + 0.01) / 2)" in str(error.value)

    log2 = np.log2((cnv + 0.01) / 2)
    log2.value_scale = "log2_ratio"
    freq = log2.plot.band_ratio(mode="both", threshold=0.3, show=False)
    assert freq["gain"].loc["9p21.3"].tolist() == [0.0, 0.0]
    assert freq["loss"].loc["9p21.3"].tolist() == [0.0, 1.0]


def test_untagged_absolute_copy_number_warns():
    cnv = _table({"9p21.3": [2, 2, 1, 3]}, value_scale=None)
    with pytest.warns(UserWarning, match="look like absolute copy numbers"):
        cnv.plot.band_ratio(show=False)


def test_missing_bands_leave_the_denominator():
    cnv = _table(
        {"9p21.3": [-1, np.nan, np.nan, np.nan], "1q21.3": [0, 0, 0, 0]},
    )
    with pytest.warns(UserWarning, match="3 of 4 samples have no data"):
        loss = cnv.plot.band_ratio(mode="loss", show=False)

    assert loss.loc["9p21.3", "A"] == 1.0  # 1 of 1 evaluable, not 1 of 2
    assert np.isnan(loss.loc["9p21.3", "B"])  # nothing evaluable, not 0%
    assert loss.loc["1q21.3"].tolist() == [0.0, 0.0]


def test_partly_missing_band_uses_the_observed_features():
    cnv = _table({"9p21.3": [np.nan, 0, 0, 0], "chr9p21.3": [-1, -1, 0, 0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss = cnv.plot.band_ratio(mode="loss", show=False)
    assert loss.loc["9p21.3", "A"] == 1.0


def test_unobserved_cells_count_as_missing():
    cnv = _table({"9p21.3": [-1, 0, 0, 0]})
    mask = pd.DataFrame(True, index=cnv.index, columns=cnv.columns)
    mask.loc["g0", "s2"] = False
    cnv.observation_mask = ObservationMask(mask)
    with pytest.warns(UserWarning, match="1 of 4 samples have no data"):
        loss = cnv.plot.band_ratio(mode="loss", show=False)
    assert loss.loc["9p21.3", "A"] == 1.0


def test_cluster_id_is_optional():
    cnv = _table({"9p21.3": [1] * 4, "1q21.3": [1] * 4})
    assert len(cnv.plot.band_ratio(show=False)) == 2

    cnv.feature_metadata["cluster"] = ["C1", "C2"]
    assert len(cnv.plot.band_ratio(show=False)) == 2
    assert list(cnv.plot.band_ratio("C1", show=False).index) == ["9p21.3"]
    with pytest.raises(ValueError, match=r"available: \['C1', 'C2'\]"):
        cnv.plot.band_ratio("C9", show=False)


def test_sample_type_filter():
    cnv = _table({"9p21.3": [1, 0, 1, 0]})
    with pytest.warns(UserWarning, match="is ignored"):
        cnv.plot.band_ratio(sample_type="T", show=False)

    cnv.sample_metadata["sample_type"] = ["T", "N", "T", "N"]
    # "T" remains the default when present.
    assert cnv.plot.band_ratio(show=False).loc["9p21.3"].tolist() == [1, 1]
    normal = cnv.plot.band_ratio(sample_type="N", show=False)
    assert normal.loc["9p21.3"].tolist() == [0, 0]
    with pytest.raises(ValueError, match="available: "):
        cnv.plot.band_ratio(sample_type="X", show=False)

    cnv.sample_metadata["sample_type"] = ["Primary", "Normal"] * 2
    with pytest.warns(UserWarning, match="pools sample types"):
        cnv.plot.band_ratio(show=False)
    cnv.sample_metadata["sample_type"] = pd.NA  # TCGA barcodes read from GISTIC
    assert cnv.plot.band_ratio(show=False).loc["9p21.3"].tolist() == [0.5, 0.5]


def test_group_col_and_order():
    cnv = _table({"9p21.3": [1, 0, 0, 0]})
    cnv.sample_metadata["stage"] = ["I", "II", "II", None]
    with pytest.warns(UserWarning, match="1 samples without a 'stage'"):
        freq = cnv.plot.band_ratio(
            group_col="stage", subtype_order=["II", "I", "absent"], show=False
        )
    assert list(freq.columns) == ["II", "I"]
    with pytest.raises(ValueError, match="No samples left"):
        cnv.plot.band_ratio(subtype_order=["LUAD"], show=False)


def test_all_missing_prerequisites_are_reported_together():
    cnv = _table({"21.3": [1] * 4})
    with pytest.raises(ValueError) as error:
        cnv.plot.band_ratio("C1", group_col="histology", show=False)
    message = str(error.value)
    assert "'cluster' column" in message
    assert "full cytobands" in message
    assert "group_col='histology'" in message
    assert "['subtype']" in message


def test_mode_both_shares_band_order_and_shows_threshold_and_n():
    cnv = _table({"9p21.3": [-1, -1, 0, 0], "1q21.3": [1, 0, 0, 0]})
    plot = cnv.plot
    freq = plot.band_ratio(mode="both", threshold=0.3, show=False)

    for mode in ("gain", "loss"):
        single = cnv.plot.band_ratio(mode=mode, threshold=0.3, show=False)
        pd.testing.assert_frame_equal(freq[mode], single)
    assert freq.loc["9p21.3", ("loss", "A")] == 1.0

    gain_ax, loss_ax = plot.fig.axes[:2]
    assert [t.get_text() for t in gain_ax.get_yticklabels()] == ["1q21.3", "9p21.3"]
    assert [t.get_text() for t in gain_ax.get_xticklabels()] == ["A\n(n=2)", "B\n(n=2)"]
    assert "> 0.3" in gain_ax.get_title()
    assert "< -0.3" in loss_ax.get_title()
    assert plot.summary()["groups"] == {"A": 2, "B": 2}
    assert get_provenance(freq)["parameters"]["threshold"] == 0.3


def test_given_axes_are_used():
    cnv = _table({"9p21.3": [1] * 4})
    fig, axes = plt.subplots(1, 2)
    cnv.plot.band_ratio(mode="both", ax=axes)
    assert plt.get_fignums() == [fig.number]
    assert all(ax.get_title() for ax in axes)
    with pytest.raises(ValueError, match="needs 2 Axes"):
        cnv.plot.band_ratio(mode="both", ax=axes[0])


def test_figure_height_scales_and_crowded_labels_are_thinned():
    def plot_bands(n_bands):
        bands = [f"{c}q{b}" for c in range(1, 23) for b in range(11, 41)][:n_bands]
        plot = _table({band: [0] * 4 for band in bands}).plot
        plot.band_ratio(show=False)
        return plot

    small, medium, huge = plot_bands(3), plot_bands(40), plot_bands(600)
    assert small.fig.get_figheight() < medium.fig.get_figheight()
    assert len(medium.fig.axes[0].get_yticks()) == 40
    assert huge.fig.get_figheight() <= 40
    assert len(huge.fig.axes[0].get_yticks()) < 600
    assert huge.summary()["warnings"]


def test_invalid_mode_and_threshold():
    cnv = _table({"9p21.3": [1] * 4})
    with pytest.raises(ValueError, match="mode must be"):
        cnv.plot.band_ratio(mode="amp", show=False)
    with pytest.raises(ValueError, match="threshold must be >= 0"):
        cnv.plot.band_ratio(mode="loss", threshold=-0.3, show=False)


def test_signature_is_explicit():
    parameters = inspect.signature(_table({"9p21.3": [1] * 4}).plot.band_ratio)
    parameters = parameters.parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in parameters.values())
    # Positional order is public through the deprecated plot_cnv_band_ratio().
    assert list(parameters) == [
        "cluster_id",
        "mode",
        "threshold",
        "sample_type",
        "subtype_order",
        "ax",
        "cmap",
        "show",
        "title",
        "group_col",
        "figsize",
    ]
    assert parameters["cluster_id"].default is None
    assert parameters["group_col"].default == "subtype"


def test_show_calls_pyplot_only_for_its_own_figure(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: calls.append(1))
    cnv = _table({"9p21.3": [1] * 4})

    cnv.plot.band_ratio(show=False)
    cnv.plot.band_ratio(show=True, ax=plt.subplots()[1])
    assert calls == []
    cnv.plot.band_ratio(show=True)
    assert calls == [1]
