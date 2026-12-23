"""Bit layout for per-class hit counts packed into one ``uint64`` per cell.

This is the low-level encoding behind
:class:`~pymaftools.core.VariantClassCountTable.VariantClassCountTable`;
query a table through its methods (``has_class()``, ``hit_count()``,
``class_count()``, ``decode_cell()``) rather than the helpers here.

``MAF.to_gene_table()`` writes ``"Multi_Hit"`` when a gene has two or more
events in a sample, which loses which classes they were. This encoding keeps
them: every variant class owns one bit position ``k`` (see ``CLASS_SLOTS``),
and bit ``k`` of the low 32 bits plus bit ``k`` of the high 32 bits form a
2-bit count for that class, read as (high, low):

====  =====  ================
high  low    events of class k
====  =====  ================
0     0      0
0     1      1
1     0      2
1     1      3 or more
====  =====  ================

A cell value of ``0`` means no recorded event; observed-versus-unobserved
state lives only in ``ObservationMask``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .MAF import MAF
from .variant_groups import FUNCTIONAL_GROUP

ENCODING_VERSION = "bit_sliced_2bit_v1"
"""Identifier of this bit layout; persisted with every saved table."""

CLASS_SLOTS: tuple[str, ...] = (*MAF.valid_variant_classification, "Unknown")
"""Variant class owning each bit position; unrecognised classes use ``"Unknown"``."""

MAX_COUNT = 3
"""Counts are capped here; a stored 3 means "3 or more"."""

TRUNCATING_CLASSES: tuple[str, ...] = (
    *(name for name, group in FUNCTIONAL_GROUP.items() if group == "Truncating"),
    "Splice_Site",
)
"""Protein-truncating classes: the ``Truncating`` functional group plus
canonical ``Splice_Site`` (``Splice_Region`` is excluded)."""

COLLAPSED_GROUP: dict[str, str] = {
    name: "Truncating" if name in TRUNCATING_CLASSES else group
    for name, group in FUNCTIONAL_GROUP.items()
    if name in TRUNCATING_CLASSES or group in ("Missense", "In-frame")
}
"""Default mapping of :meth:`SmallVariationTable.collapse_classes`: coding
classes to ``Missense``, ``Truncating`` (``TRUNCATING_CLASSES``) or
``In-frame``. Extend it with ``COLLAPSED_GROUP | {...}``."""

_SLOT = {name: position for position, name in enumerate(CLASS_SLOTS)}
_LOW_PLANE = np.uint64(0xFFFFFFFF)
_HIGH_SHIFT = np.uint64(32)

if len(CLASS_SLOTS) > 32:  # pragma: no cover - guards future edits of CLASS_SLOTS
    raise RuntimeError("bit_sliced_2bit_v1 holds at most 32 variant classes.")


def slot_position(
    variant_class: str, class_slots: tuple[str, ...] = CLASS_SLOTS
) -> int:
    """Bit position of ``variant_class``; ``KeyError`` lists the valid names."""
    try:
        return class_slots.index(variant_class)
    except ValueError:
        raise KeyError(
            f"Unknown variant class {variant_class!r}. Valid classes: "
            f"{list(class_slots)}."
        ) from None


def encode_events(
    genes: Iterable[object],
    samples: Iterable[object],
    classes: Iterable[object],
) -> pd.Series:
    """Encode one event per position into a ``(gene, sample) -> uint64`` Series.

    Events with a missing gene or sample are dropped (they have no cell).
    Unrecognised or missing classes are counted under ``"Unknown"`` with a
    warning.
    """
    events = pd.DataFrame(
        {"gene": list(genes), "sample": list(samples), "cls": list(classes)}
    ).dropna(subset=["gene", "sample"])
    unknown = sorted(set(events["cls"].dropna().astype(str)) - set(CLASS_SLOTS))
    missing = int(events["cls"].isna().sum())
    if unknown or missing:
        described = [*unknown[:6]] + ([f"{missing} missing"] if missing else [])
        warnings.warn(
            f"Variant classes {described} have no bit position and are "
            "counted under 'Unknown'.",
            UserWarning,
            stacklevel=3,
        )
    events["slot"] = events["cls"].map(_SLOT).fillna(_SLOT["Unknown"]).astype(int)

    counts = events.groupby(["gene", "sample", "slot"]).size().clip(upper=MAX_COUNT)
    slot = counts.index.get_level_values("slot").to_numpy(dtype=np.uint64)
    count = counts.to_numpy(dtype=np.uint64)
    low_bit = (count & np.uint64(1)) << slot
    high_bit = ((count >> np.uint64(1)) & np.uint64(1)) << (slot + _HIGH_SHIFT)
    # Each class owns distinct bits, so summing per cell equals OR-ing them.
    bits = pd.Series(low_bit | high_bit, index=counts.index.droplevel("slot"))
    return bits.groupby(level=["gene", "sample"]).sum().astype(np.uint64)


def count_array(codes: np.ndarray, position: int) -> np.ndarray:
    """Capped event count (0-3) of the class at bit ``position``, as int64."""
    bit = np.uint64(position)
    low = (codes >> bit) & np.uint64(1)
    high = (codes >> (bit + _HIGH_SHIFT)) & np.uint64(1)
    return (high << np.uint64(1) | low).astype(np.int64)


def presence_array(codes: np.ndarray, positions: Iterable[int]) -> np.ndarray:
    """Whether any class at ``positions`` has at least one event, as bool."""
    slot_mask = np.uint64(0)
    for position in positions:
        slot_mask |= np.uint64(1) << np.uint64(position)
    present = (codes & _LOW_PLANE) | (codes >> _HIGH_SHIFT)
    return (present & slot_mask) != 0


def decode(code: int, class_slots: tuple[str, ...] = CLASS_SLOTS) -> dict[str, int]:
    """Class -> count for one cell value, e.g. ``{"Nonsense_Mutation": 2}``."""
    code = np.uint64(code)
    result = {}
    for position, name in enumerate(class_slots):
        count = int(count_array(code, position))
        if count:
            result[name] = count
    return result
