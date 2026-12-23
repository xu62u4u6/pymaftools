"""A lollipop draws the amino-acid positions of exactly one transcript (#85)."""

from __future__ import annotations

import itertools
import json
import re
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.text import Text

from pymaftools import MAF, load_example_maf


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _gene_maf(*rows: dict) -> MAF:
    """One missense event in GENEX per dict, each in its own sample."""
    return MAF(
        pd.DataFrame(
            [
                {
                    "Hugo_Symbol": "GENEX",
                    "sample_ID": f"S{number}",
                    "Variant_Classification": "Missense_Mutation",
                    **row,
                }
                for number, row in enumerate(rows)
            ]
        )
    )


def _on(transcript, protein_position, **columns) -> dict:
    return {
        "Transcript_ID": transcript,
        "Protein_position": protein_position,
        **columns,
    }


def _every_order(maf: MAF):
    for order in itertools.permutations(range(len(maf))):
        yield MAF(maf.iloc[list(order)])


def _without_warnings(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call(*args, **kwargs)


def _drawn_text(plot) -> str:
    return "\n".join(text.get_text() for text in plot.fig.findobj(Text))


def _missense(position: int, count: int) -> dict:
    return {"position": position, "type": "Missense_Mutation", "count": count}


# --------------------------------------------------------------------------
# several transcripts, no way to choose
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "canonical", [{}, {"CANONICAL": None}, {"CANONICAL": ""}, {"CANONICAL": "YES"}]
)
def test_ambiguous_transcripts_raise_with_a_working_call(canonical):
    maf = _gene_maf(
        _on("ENST1", "50/100", **canonical),
        _on("ENST2", "50/200", **canonical),
        _on("ENST2", "70/200", **canonical),
    )

    messages = set()
    for rows in _every_order(maf):
        for call in (rows.get_protein_info, rows.plot.lollipop):
            with pytest.raises(ValueError) as error:
                call("GENEX")
            messages.add(str(error.value))

    assert len(messages) == 1, "the message must not depend on row order"
    message = messages.pop()
    assert "GENEX is annotated on 2 transcripts" in message
    assert re.search(r"ENST2: 2 mutation\(s\), 200 aa.*\n.*ENST1: 1 mutation", message)
    fixing_call = re.search(r"maf\.plot\.lollipop\(.*?\)", message).group()
    with pytest.warns(UserWarning, match="No protein domains"):
        plot = eval(fixing_call, {"maf": maf})
    assert (plot.transcript, plot.protein_length) == ("ENST2", 200)


# --------------------------------------------------------------------------
# transcript=
# --------------------------------------------------------------------------


def test_transcript_argument_uses_only_that_transcript():
    maf = _gene_maf(
        _on("ENST1", "50/100"), _on("ENST2", "50/200"), _on("ENST2", "70/200")
    )
    for rows in _every_order(maf):
        assert _without_warnings(
            rows.get_protein_info, "GENEX", transcript="ENST1"
        ) == (100, [_missense(50, 1)])
        assert _without_warnings(
            rows.get_protein_info, "GENEX", transcript="ENST2"
        ) == (200, [_missense(50, 1), _missense(70, 1)])


def test_unknown_transcript_raises_and_lists_the_available_ones():
    maf = _gene_maf(_on("ENST1", "50/100"), _on("ENST2", "50/200"))
    with pytest.raises(ValueError, match=r"'ENST9'(.|\n)*ENST1: 1(.|\n)*ENST2: 1"):
        maf.plot.lollipop("GENEX", transcript="ENST9")
    single = _gene_maf(_on("ENST1", "50/100"))
    with pytest.raises(ValueError, match=r"'ENST9'(.|\n)*ENST1: 1"):
        single.plot.lollipop("GENEX", transcript="ENST9")


def test_transcript_argument_without_transcript_ids_raises():
    for maf in (
        _gene_maf({"Protein_position": "50/100"}),
        _gene_maf(_on("", "50/100")),
    ):
        with pytest.raises(ValueError, match="no transcript ID for GENEX"):
            maf.get_protein_info("GENEX", transcript="ENST1")


def test_absent_gene_is_reported_before_the_transcript():
    maf = _gene_maf(_on("ENST1", "50/100", HGVSp_Short="p.A50T"))
    with pytest.raises(ValueError, match="'ABSENT' has no mutations in this MAF"):
        maf.plot.lollipop("ABSENT", transcript="ENST1")


# --------------------------------------------------------------------------
# CANONICAL
# --------------------------------------------------------------------------


def test_the_only_canonical_transcript_is_used_with_a_warning():
    maf = _gene_maf(
        _on("ENST1", "50/100", CANONICAL="YES"),
        _on("ENST1", "50/100", CANONICAL=None),
        _on("ENST2", "50/200", CANONICAL=None),
        _on(None, "60/200", CANONICAL=None),
    )
    for rows in _every_order(maf):
        with pytest.warns(UserWarning) as caught:
            result = rows.get_protein_info("GENEX")
        assert result == (100, [_missense(50, 2)])
        [warning] = caught
        message = str(warning.message)
        assert "canonical transcript ENST1" in message
        assert "leaving out 2 of 4 mutation(s)" in message
        assert "ENST2: 1 mutation(s), 200 aa" in message
        assert "no transcript ID: 1 mutation(s), 200 aa" in message
        assert "maf.plot.lollipop('GENEX', transcript='ENST2')" in message
        assert warning.filename == __file__


# --------------------------------------------------------------------------
# transcript ID spelling
# --------------------------------------------------------------------------


def test_transcript_versions_are_one_transcript_when_the_protein_is_the_same():
    maf = _gene_maf(
        _on("ENST00000000001.6", "50/100"), _on("ENST00000000001", "50/100")
    )
    assert _without_warnings(maf.get_protein_info, "GENEX") == (100, [_missense(50, 2)])
    for requested, count in [
        ("ENST00000000001", 2),
        ("ENST00000000001.6", 1),  # exactly that version
        ("ENST00000000001.7", 1),  # only the row that states no version
    ]:
        assert maf.get_protein_info("GENEX", transcript=requested) == (
            100,
            [_missense(50, count)],
        )


def test_another_version_than_requested_is_not_substituted():
    maf = _gene_maf(_on("ENST00000000001.6", "50/100"))
    with pytest.raises(ValueError, match=r"001\.7'(.|\n)*ENST00000000001\.6: 1"):
        maf.get_protein_info("GENEX", transcript="ENST00000000001.7")


def test_transcript_versions_with_different_proteins_raise():
    maf = _gene_maf(
        _on("ENST00000000001.6", "50/100"), _on("ENST00000000001.7", "50/120")
    )
    for rows in _every_order(maf):
        with pytest.raises(ValueError, match="100 aa: 1.*120 aa: 1"):
            rows.get_protein_info("GENEX")
    assert maf.get_protein_info("GENEX", transcript="ENST00000000001.7") == (
        120,
        [_missense(50, 1)],
    )


def test_numbered_isoforms_of_other_annotations_stay_separate():
    maf = _gene_maf(_on("AT1G01010.1", "50/100"), _on("AT1G01010.2", "50/100"))
    with pytest.raises(ValueError, match="annotated on 2 transcripts"):
        maf.get_protein_info("GENEX")


@pytest.mark.parametrize("blank", [None, "", " ", ".", "-", "NA"])
def test_rows_without_a_transcript_id_are_left_out_with_a_warning(blank):
    maf = _gene_maf(_on("ENST1", "50/100"), _on(blank, "50/200"))
    for rows in _every_order(maf):
        with pytest.warns(UserWarning, match=r"leaving out 1 of 2 mutation\(s\)"):
            assert rows.get_protein_info("GENEX") == (100, [_missense(50, 1)])


@pytest.mark.parametrize("column", ["RefSeq", "Annotation_Transcript"])
def test_other_transcript_columns_are_used_when_transcript_id_is_absent(column):
    maf = _gene_maf(
        {column: "NM_000001.2", "Protein_position": "50/100"},
        {column: "NM_000002.1", "Protein_position": "50/200"},
    )
    with pytest.raises(ValueError, match="annotated on 2 transcripts"):
        maf.get_protein_info("GENEX")
    assert maf.get_protein_info("GENEX", transcript="NM_000002") == (
        200,
        [_missense(50, 1)],
    )


def test_refseq_does_not_split_one_ensembl_transcript():
    maf = _gene_maf(
        _on("ENST1", "50/100", RefSeq="NM_000001.2;NM_000002.1"),
        _on("ENST1", "50/100", RefSeq="NM_000001.2"),
    )
    assert _without_warnings(maf.get_protein_info, "GENEX") == (100, [_missense(50, 2)])


# --------------------------------------------------------------------------
# no transcript information
# --------------------------------------------------------------------------


def test_several_protein_lengths_without_transcripts_raise_with_a_working_call():
    maf = _gene_maf(
        {"Protein_position": "50/100"},
        {"Protein_position": "50/200"},
        {"Protein_position": "60/200"},
        {"Protein_position": None},
    )
    messages = set()
    for rows in _every_order(maf):
        with pytest.raises(ValueError) as error:
            rows.plot.lollipop("GENEX")
        messages.add(str(error.value))
    [message] = messages
    assert "200 aa: 2 mutation(s), 100 aa: 1 mutation(s)" in message
    fixing_call = re.search(r"maf\[.*\]\.plot\.lollipop\(.*?\)", message).group()
    with pytest.warns(UserWarning, match="No protein domains"):
        plot = eval(fixing_call, {"maf": maf})
    assert plot.protein_length == 200
    assert plot.mutations == [_missense(50, 1), _missense(60, 1)]


def test_one_protein_length_without_transcripts_is_unchanged():
    maf = _gene_maf({"Protein_position": "50/100"}, {"Protein_position": "50"})
    assert _without_warnings(maf.get_protein_info, "GENEX") == (100, [_missense(50, 2)])


def test_transcripts_without_a_drawable_position_do_not_count():
    maf = _gene_maf(
        _on("ENST1", "50/100"),
        _on("ENST2", None, Variant_Classification="Splice_Site"),
    )
    assert _without_warnings(maf.get_protein_info, "GENEX") == (100, [_missense(50, 1)])


# --------------------------------------------------------------------------
# the figure says which transcript it shows
# --------------------------------------------------------------------------


def test_figure_and_summary_name_the_transcript(tmp_path):
    maf = load_example_maf()
    gene = (
        maf.filter_maf(MAF.nonsynonymous_types)
        .dropna(subset=["Protein_position"])["Hugo_Symbol"]
        .iloc[0]
    )
    [transcript] = maf.loc[maf["Hugo_Symbol"] == gene, "Transcript_ID"].unique()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # domain table may lack this length
        plot = maf.plot.lollipop(gene).plot()
    assert transcript in plot.ax_main.get_xlabel()

    plot.save(tmp_path / "lollipop.png", dpi=50, summary=True)
    record = json.loads((tmp_path / "lollipop.json").read_text())
    assert record["transcript"] == transcript
    assert record["protein_name"] == gene
    assert record["protein_length"] == plot.protein_length


def test_figure_without_transcript_ids_says_nothing_about_one():
    maf = _gene_maf({"Protein_position": "50/100"})
    with pytest.warns(UserWarning, match="No protein domains"):
        plot = maf.plot.lollipop("GENEX").plot()
    assert plot.ax_main.get_xlabel() == "Amino Acid Position"
    assert plot.summary()["transcript"] is None


# --------------------------------------------------------------------------
# the figure says when mutations are left out
# --------------------------------------------------------------------------

_ON_TWO_TRANSCRIPTS = (
    _on("ENST1", "50/100", CANONICAL="YES"),
    _on("ENST2", "50/200", CANONICAL=None),
    _on("ENST2", "70/200", CANONICAL=None),
)


@pytest.mark.filterwarnings("ignore:No protein domains", "ignore:GENEX. using")
@pytest.mark.parametrize(
    ("rows", "transcript", "shown", "total", "note"),
    [
        (
            _ON_TWO_TRANSCRIPTS,
            None,
            1,
            3,
            "1 of 3 mutations; 2 on other transcripts not shown",
        ),
        (
            _ON_TWO_TRANSCRIPTS,
            "ENST2",
            2,
            3,
            "2 of 3 mutations; 1 on other transcripts not shown",
        ),
        (
            (_on("ENST1", "50/100"), _on(None, "50/100")),
            None,
            1,
            2,
            "1 of 2 mutations; 1 without a transcript ID not shown",
        ),
        (
            (*_ON_TWO_TRANSCRIPTS, _on("", "50/200", CANONICAL=None)),
            "ENST1",
            1,
            4,
            "1 of 4 mutations; 2 on other transcripts and 1 without a transcript ID "
            "not shown",
        ),
    ],
)
def test_figure_and_summary_state_the_mutations_left_out(
    rows, transcript, shown, total, note
):
    plot = _gene_maf(*rows).plot.lollipop("GENEX", transcript=transcript).plot()

    assert note in _drawn_text(plot)
    record = plot.summary()
    assert (record["n_mutations_shown"], record["n_mutations_total"]) == (shown, total)
    assert note in record["warnings"]


@pytest.mark.filterwarnings("ignore:No protein domains")
@pytest.mark.parametrize("transcript", [None, "ENST1"])
def test_nothing_is_said_when_every_mutation_is_shown(transcript):
    maf = _gene_maf(_on("ENST1", "50/100"), _on("ENST1", "50/100"))
    plot = maf.plot.lollipop("GENEX", transcript=transcript).plot()

    assert "not shown" not in _drawn_text(plot)
    record = plot.summary()
    assert (record["n_mutations_shown"], record["n_mutations_total"]) == (2, 2)
    assert record["warnings"] == []


@pytest.mark.filterwarnings("ignore:No protein domains", "ignore:GENEX. using")
def test_left_out_note_fits_the_default_figure():
    longest = [
        *[_on("NM_001206979;NM_001206980", "50/100", CANONICAL="YES")] * 1234,
        *[_on("NM_002837", "50/200", CANONICAL=None)] * 1234,
        *[_on(None, "50/200", CANONICAL=None)] * 1234,
    ]
    plot = _gene_maf(*longest).plot.lollipop("GENEX").plot()
    plot.fig.draw_without_rendering()

    [note] = [t for t in plot.ax_main.findobj(Text) if "not shown" in t.get_text()]
    box = note.get_window_extent()
    assert plot.fig.bbox.contains(box.x0, box.y0)
    assert plot.fig.bbox.contains(box.x1, box.y1)
    for text in plot.fig.findobj(Text):
        if text is not note and text.get_text().strip() and text.get_visible():
            assert not box.overlaps(text.get_window_extent()), text.get_text()
