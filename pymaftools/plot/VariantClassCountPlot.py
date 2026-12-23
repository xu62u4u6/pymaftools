"""Plot accessor for :class:`~pymaftools.core.VariantClassCountTable`.

Cells of a ``VariantClassCountTable`` are bit-packed codes, which the existing
plots would read as numbers or unknown labels. Each supported plot first
converts the table to the representation that plot already understands, so the
figure is correct by construction, and records the conversion in the figure
summary. Plots with no faithful conversion raise with the call to use instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NoReturn

from .BasePlot import raise_accessor_not_callable
from .PivotStatsPlot import PivotStatsPlot

if TYPE_CHECKING:
    from ..core.VariantClassCountTable import VariantClassCountTable

DECODED_FOR_ONCOPLOT = {
    "source": "VariantClassCountTable",
    "via": "to_summary_table()",
    "lossy": (
        "Cells with two or more events are drawn as 'Multi_Hit' (per-class "
        "counts are not shown); classes outside class_slots appear as 'Unknown'."
    ),
}


class VariantClassCountPlot:
    """``table.plot`` for a ``VariantClassCountTable``: decode, then delegate."""

    def __init__(self, table: "VariantClassCountTable") -> None:
        self.table = table

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise_accessor_not_callable(self, "table")

    def oncoplot(self, **kwargs: Any):
        """OncoPlot of the decoded summary table (same figure as the legacy
        ``MAF.to_gene_table()`` path). Takes the same arguments as
        :meth:`PivotStatsPlot.oncoplot`; the returned OncoPlot's summary
        records the conversion under ``"decoded_from"``."""
        oncoplot = self.table.to_summary_table().plot.oncoplot(**kwargs)
        oncoplot.decoded_from = dict(DECODED_FOR_ONCOPLOT)
        return oncoplot

    def somatic_interactions(self, *args: Any, **kwargs: Any):
        """Interaction heatmap on presence (any event), via ``to_binary_table()``.
        Takes the same arguments as :meth:`PivotStatsPlot.somatic_interactions`."""
        return self.table.to_binary_table().plot.somatic_interactions(*args, **kwargs)

    def __getattr__(self, name: str):
        if not name.startswith("_") and hasattr(PivotStatsPlot, name):
            raise TypeError(
                f"table.plot.{name}() cannot run on VariantClassCountTable codes "
                "(cells are bit-packed per-class counts, not numbers). Convert "
                f"explicitly first, e.g. table.to_binary_table().plot.{name}(...) "
                f"for presence or table.hit_count().plot.{name}(...) for event "
                "counts."
            )
        raise AttributeError(
            f"'VariantClassCountPlot' object has no attribute '{name}'"
        )
