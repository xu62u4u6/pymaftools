import numpy as np
import pandas as pd
import pytest

from pymaftools.core import class_counts
from pymaftools.core.MAF import MAF


def _maf(rows):
    """rows: (gene, sample, variant_class) tuples, one event each."""
    genes, samples, classes = zip(*rows)
    n = len(rows)
    return MAF(
        pd.DataFrame(
            {
                "Hugo_Symbol": genes,
                "Chromosome": ["chr1"] * n,
                "Start_Position": range(100, 100 + n),
                "End_Position": range(100, 100 + n),
                "Reference_Allele": ["C"] * n,
                "Tumor_Seq_Allele1": ["C"] * n,
                "Tumor_Seq_Allele2": ["T"] * n,
                "Variant_Classification": classes,
                "Variant_Type": ["SNP"] * n,
                "Tumor_Sample_Barcode": samples,
                "sample_ID": samples,
            }
        )
    )


def test_two_truncating_classes_survive_multi_hit():
    """The case 'Multi_Hit' used to hide: Nonsense + Frame_Shift in TP53."""
    maf = _maf(
        [
            ("TP53", "s1", "Nonsense_Mutation"),
            ("TP53", "s1", "Frame_Shift_Del"),
            ("TTN", "s1", "Missense_Mutation"),
            ("TTN", "s1", "Missense_Mutation"),
        ]
    )
    assert maf.to_gene_table().loc["TP53", "s1"] == "Multi_Hit"

    table = maf.to_variant_class_counts()
    truncating = class_counts.TRUNCATING_CLASSES

    assert table.decode_cell("TP53", "s1") == {
        "Nonsense_Mutation": 1,
        "Frame_Shift_Del": 1,
    }
    assert table.has_class(truncating).loc["TP53", "s1"]
    assert not table.has_class(truncating).loc["TTN", "s1"]
    # Two truncating events of different classes still count as two.
    assert table.hit_count(truncating).loc["TP53", "s1"] == 2


@pytest.mark.parametrize("n_events, stored", [(1, 1), (2, 2), (3, 3), (4, 3)])
def test_same_class_count_is_capped_at_three(n_events, stored):
    maf = _maf([("TP53", "s1", "Missense_Mutation")] * n_events)

    table = maf.to_variant_class_counts()

    assert table.class_count("Missense_Mutation").loc["TP53", "s1"] == stored


def test_nonzero_cells_match_gene_table_and_universe():
    maf = _maf(
        [
            ("TP53", "s1", "Missense_Mutation"),
            ("KRAS", "s2", "Missense_Mutation"),
            ("EGFR", "s2", "In_Frame_Del"),
            ("EGFR", "s2", "Missense_Mutation"),
        ]
    )
    universe = ["s1", "s2", "s3"]

    gene_table = maf.to_gene_table(samples=universe)
    class_table = maf.to_variant_class_counts(samples=universe)

    assert class_table.values.dtype == np.uint64
    pd.testing.assert_index_equal(class_table.index, gene_table.index)
    pd.testing.assert_index_equal(class_table.columns, gene_table.columns)
    pd.testing.assert_frame_equal(
        pd.DataFrame(class_table != 0), pd.DataFrame(gene_table != False)  # noqa: E712
    )
    pd.testing.assert_frame_equal(class_table.sample_metadata, gene_table.sample_metadata)
    assert (pd.DataFrame(class_table)["s3"] == 0).all()  # zero-event sample kept


def test_layout_is_high_and_low_planes():
    """Bit k of the low and high 32 bits form class k's count (high, low)."""
    missense = class_counts.CLASS_SLOTS.index("Missense_Mutation")
    nonsense = class_counts.CLASS_SLOTS.index("Nonsense_Mutation")
    maf = _maf(
        [
            ("TP53", "s1", "Missense_Mutation"),
            ("TP53", "s1", "Nonsense_Mutation"),
            ("TP53", "s1", "Nonsense_Mutation"),
        ]
    )

    code = int(maf.to_variant_class_counts().loc["TP53", "s1"])

    assert code == (1 << missense) | (1 << (nonsense + 32))


def test_unknown_class_warns_and_is_kept():
    maf = _maf([("TP53", "s1", "Made_Up_Class")])

    with pytest.warns(UserWarning, match="Unknown"):
        table = class_counts.encode_events(
            maf["Hugo_Symbol"], maf["sample_ID"], maf["Variant_Classification"]
        )

    assert class_counts.decode(table.loc[("TP53", "s1")]) == {"Unknown": 1}


def test_query_names_valid_classes_on_typo():
    table = _maf([("TP53", "s1", "Missense_Mutation")]).to_variant_class_counts()

    with pytest.raises(KeyError, match="Valid classes"):
        table.class_count("Missense")
