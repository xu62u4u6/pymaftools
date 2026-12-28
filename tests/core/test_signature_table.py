"""Signature exposure orientation and plotting regressions."""

import warnings

import pandas as pd
import pytest

from pymaftools.core.SignatureTable import SignatureTable


def test_read_signature_defaults_to_samples_by_signatures_sigprofiler_layout(tmp_path):
    path = tmp_path / "Assignment_Solution_Activities.txt"
    pd.DataFrame(
        {"SBS1": [0.7, 0.2], "SBS5": [0.3, 0.8]},
        index=["S1", "S2"],
    ).to_csv(path, sep="\t")

    table = SignatureTable.read_signature(path)

    assert list(table.index) == ["SBS1", "SBS5"]
    assert list(table.columns) == ["S1", "S2"]
    assert table.loc["SBS5", "S2"] == pytest.approx(0.8)


def test_read_signature_accepts_explicit_signatures_by_samples_orientation(tmp_path):
    path = tmp_path / "exposures.tsv"
    pd.DataFrame(
        {"S1": [0.7, 0.3], "S2": [0.2, 0.8]},
        index=["SBS1", "SBS5"],
    ).to_csv(path, sep="\t")

    table = SignatureTable.read_signature(path, orientation="signatures_by_samples")

    assert list(table.index) == ["SBS1", "SBS5"]
    assert list(table.columns) == ["S1", "S2"]
    assert table.loc["SBS5", "S2"] == pytest.approx(0.8)


def test_read_signature_rejects_ambiguous_orientation_name(tmp_path):
    path = tmp_path / "exposures.tsv"
    pd.DataFrame({"SBS1": [1.0]}, index=["S1"]).to_csv(path, sep="\t")

    with pytest.raises(ValueError, match="signatures_by_samples"):
        SignatureTable.read_signature(path, orientation="auto")


@pytest.mark.parametrize(
    "orientation, suggested",
    [
        ("samples_by_signatures", "signatures_by_samples"),
        ("signatures_by_samples", "samples_by_signatures"),
    ],
)
@pytest.mark.parametrize("names", [["SBS1", "SBS7a"], ["DBS2", "DBS4"], ["ID1", "ID8"]])
def test_read_signature_warns_when_labels_contradict_orientation(
    tmp_path, orientation, suggested, names
):
    path = tmp_path / "exposures.tsv"
    frame = pd.DataFrame([[0.7, 0.2], [0.3, 0.8]], index=names, columns=["P1", "P2"])
    if orientation == "signatures_by_samples":
        frame = frame.T
    frame.to_csv(path, sep="\t")

    with pytest.warns(UserWarning, match=suggested):
        SignatureTable.read_signature(path, orientation=orientation)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = SignatureTable.read_signature(path, orientation=suggested)
    assert list(table.index) == names


def test_read_signature_does_not_mistake_sample_ids_for_signatures(tmp_path):
    path = tmp_path / "exposures.tsv"
    for samples, signatures in (
        (["ID1", "ID2"], ["SBS1", "SBS5"]),
        (["ID001", "ID002"], ["Smoking", "Aging"]),
    ):
        pd.DataFrame(1.0, index=samples, columns=signatures).to_csv(path, sep="\t")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            SignatureTable.read_signature(path)
