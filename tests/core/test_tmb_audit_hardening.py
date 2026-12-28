"""calculate_tmb_audit() inputs that used to give a wrong TMB silently (#110)."""

import warnings

import pandas as pd
import pytest

from pymaftools import MAF
from pymaftools.core.SampleManifest import SampleManifest
from pymaftools.plot.wes import infer_vaf


def _maf(classes=("Missense_Mutation", "Silent", "Missense_Mutation"), **columns):
    n = len(classes)
    return MAF(
        {
            "Hugo_Symbol": [f"GENE{i}" for i in range(n)],
            "Chromosome": ["1"] * n,
            "Start_Position": list(range(1, n + 1)),
            "End_Position": list(range(1, n + 1)),
            "Reference_Allele": ["C"] * n,
            "Tumor_Seq_Allele1": ["C"] * n,
            "Tumor_Seq_Allele2": ["T"] * n,
            "Variant_Classification": list(classes),
            "sample_ID": ["S1"] * (n - 1) + ["S2"],
            **columns,
        }
    )


def _manifest(**columns):
    frame = pd.DataFrame(
        {"patient_id": ["P1", "P2", "P3"], "eligible": True, **columns},
        index=["S1", "S2", "S3"],
    )
    return SampleManifest(frame)


@pytest.fixture
def no_user_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        yield


def test_scalar_callable_mb_needs_no_manifest(no_user_warnings):
    audit = _maf().calculate_tmb_audit(
        callable_mb=2.0, variant_classifications=MAF.nonsynonymous_types
    )

    assert audit.summary["mutation_count"].to_dict() == {"S1": 1, "S2": 1}
    assert audit.summary["TMB"].tolist() == [0.5, 0.5]
    assert "patient_id" not in audit.summary
    assert audit.provenance.parameters["callable_mb"] == 2.0
    assert audit.provenance.sample_universe["source"] == "maf_events"
    audit.to_json()


@pytest.mark.parametrize("attached", [True, False])
def test_scalar_callable_mb_keeps_manifest_samples_without_mutations(attached):
    maf = _maf()
    arguments = [_manifest()]
    if attached:
        maf.sample_manifest = arguments.pop()

    audit = maf.calculate_tmb_audit(
        *arguments, callable_mb=2.0, variant_classifications=["Silent"]
    )

    assert audit.summary["mutation_count"].to_dict() == {"S1": 1, "S2": 0, "S3": 0}
    assert audit.provenance.sample_universe["source"] == "sample_manifest"


def test_missing_territory_error_shows_both_ways():
    with pytest.raises(ValueError) as error:
        _maf().calculate_tmb_audit()
    for hint in ("callable_mb=35.8", "SampleManifest", "patient_id", "eligible"):
        assert hint in str(error.value)


def test_territory_given_twice_is_rejected():
    with pytest.raises(ValueError, match="not both"):
        _maf().calculate_tmb_audit(_manifest(callable_mb=30.0), callable_mb=35.8)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_scalar_callable_mb_must_be_positive(value):
    with pytest.raises(ValueError, match="positive callable territory"):
        _maf().calculate_tmb_audit(callable_mb=value)


@pytest.mark.parametrize("value", [True, [35.8, 35.8]])
def test_scalar_callable_mb_must_be_one_number(value):
    with pytest.raises(TypeError, match="one number in megabases"):
        _maf().calculate_tmb_audit(callable_mb=value)


def test_silent_in_the_numerator_warns():
    with pytest.warns(UserWarning, match=r"1 of 3 .*Silent.*nonsynonymous_types") as w:
        audit = _maf().calculate_tmb_audit(callable_mb=1.0)
    assert audit.summary["mutation_count"].to_dict() == {"S1": 2, "S2": 1}
    assert w[0].filename == __file__


def test_nonsynonymous_events_and_aliases_do_not_warn(no_user_warnings):
    maf = _maf(["Missense_Mutation", "MISSENSE"])
    maf.calculate_tmb_audit(callable_mb=1.0)
    _maf().calculate_tmb_audit(
        callable_mb=1.0, variant_classifications=["Missense_Mutation", "Silent"]
    )


@pytest.mark.parametrize("classes", [["missense"], []])
def test_unknown_classes_raise_instead_of_zero(classes):
    with pytest.raises(ValueError, match="Missense_Mutation"):
        _maf().calculate_tmb_audit(callable_mb=1.0, variant_classifications=classes)


def test_class_string_is_rejected():
    with pytest.raises(TypeError, match="list of class names"):
        _maf().calculate_tmb_audit(callable_mb=1.0, variant_classifications="Silent")


def test_partly_unknown_classes_warn():
    with pytest.warns(UserWarning, match=r"unknown class\(es\) \['nonsense'\]"):
        audit = _maf().calculate_tmb_audit(
            callable_mb=1.0,
            variant_classifications=["Missense_Mutation", "nonsense"],
        )
    assert audit.summary["mutation_count"].sum() == 2


def test_known_class_matching_no_event_warns():
    with pytest.warns(UserWarning, match="normalize_variant_classifications"):
        _maf(["MISSENSE", "MISSENSE"]).calculate_tmb_audit(
            callable_mb=1.0, variant_classifications=MAF.nonsynonymous_types
        )


@pytest.mark.parametrize("scalar", [True, False])
def test_territory_in_base_pairs_warns(scalar):
    given = (
        {"callable_mb": 35.8e6}
        if scalar
        else {"sample_manifest": _manifest(callable_mb=35.8e6)}
    )
    with pytest.warns(UserWarning, match="base pairs"):
        _maf().calculate_tmb_audit(
            **given, variant_classifications=MAF.nonsynonymous_types
        )


def test_whole_genome_territory_does_not_warn(no_user_warnings):
    _maf().calculate_tmb_audit(
        callable_mb=3100, variant_classifications=MAF.nonsynonymous_types
    )


# --- one VAF resolution for infer_vaf, filter_events and the TMB audit -------


@pytest.mark.parametrize(
    "columns",
    [
        {"t_alt_count": [1, 30, 30], "t_depth": 100, "VAF": [0.9, 0.0, 0.0]},
        {"t_alt_count": [1, 30, 30], "t_ref_count": [99, 70, 70], "t_vaf": 0.0},
        {"VAF": [0.01, 0.3, 0.3], "t_vaf": [0.9, 0.0, 0.0]},
        {"tumor_f": [0.01, 0.3, 0.3], "AF": 0.0},
        {"i_TumorVAF_WU": [1.0, 30.0, 30.0]},
    ],
)
@pytest.mark.filterwarnings("ignore:VAF column:UserWarning")
def test_every_entry_point_resolves_the_same_vaf(columns):
    maf = _maf(["Missense_Mutation"] * 3, **columns)

    assert infer_vaf(maf).tolist() == pytest.approx([0.01, 0.3, 0.3])
    kept = maf.filter_events(min_vaf=0.05)
    assert kept["Hugo_Symbol"].tolist() == ["GENE1", "GENE2"]
    audit = maf.calculate_tmb_audit(callable_mb=1.0, min_vaf=0.05)
    assert audit.included_events()["Hugo_Symbol"].tolist() == ["GENE1", "GENE2"]


@pytest.mark.parametrize(
    "resolve", [infer_vaf, lambda maf: maf.filter_events(min_vaf=0.05)]
)
def test_percent_vaf_is_rescaled_with_a_warning(resolve):
    maf = _maf(VAF=[1.0, 30.0, 45.0])
    with pytest.warns(UserWarning, match="dividing it by 100") as caught:
        resolve(maf)
    assert caught[0].filename == __file__


def test_one_outlier_does_not_rescale_fractions():
    vaf = [0.2] * 30 + [1.01]
    maf = _maf(["Silent"] * 31, VAF=vaf)
    with pytest.warns(UserWarning, match="not rescaled"):
        assert infer_vaf(maf).tolist() == vaf


def test_fraction_vaf_does_not_warn(no_user_warnings):
    assert infer_vaf(_maf(VAF=[0.1, 0.5, 1.0])).tolist() == [0.1, 0.5, 1.0]
