from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING

import pandas as pd

from .PivotTable import PivotTable

if TYPE_CHECKING:
    from ..plot.SignatureTablePlot import SignatureTablePlot

# COSMIC names (SBS7a, DBS2, ID8) and SigProfiler de novo names (SBS96A). ID is
# limited to two digits so sample names such as "ID001" do not match.
_SIGNATURE_LABEL = re.compile(r"(?:(?:SBS|DBS)\d+[A-Za-z]*|ID[1-9]\d?[a-z]?)")


def _mostly_signature_names(labels: Iterable[object]) -> bool:
    """Whether at least half of ``labels`` look like mutational signatures."""
    matches = [bool(_SIGNATURE_LABEL.fullmatch(str(label))) for label in labels]
    return bool(matches) and sum(matches) * 2 >= len(matches)


class SignatureTable(PivotTable):
    """
    Table for handling COSMIC Single Base Substitution (SBS) signature data.

    Inherits from PivotTable and provides a convenience class method
    for reading signature weight files.
    """

    @property
    def plot(self) -> "SignatureTablePlot":
        """Access signature-specific plotting plus the shared plotters.

        Each access returns a new plotter. Keep it in a variable to save or
        summarise the figure afterwards::

            plotter = table.plot
            plotter.stacked_bar()
            plotter.save("signatures.png", summary=True)
        """
        from ..plot.SignatureTablePlot import SignatureTablePlot

        return SignatureTablePlot(self)

    @classmethod
    def read_signature(
        cls,
        file_path: str,
        *,
        orientation: str = "samples_by_signatures",
    ) -> SignatureTable:
        """
        Read a signature weight file and return a SignatureTable.

        Parameters
        ----------
        file_path : str
            Path to a tab-separated signature exposure file.
        orientation : {"samples_by_signatures", "signatures_by_samples"}, \
default "samples_by_signatures"
            Orientation of the input file. Defaults to ``"samples_by_signatures"``
            (rows = samples, columns = signatures), matching SigProfilerExtractor /
            SigProfilerAssignment ``*_Activities.txt`` files and legacy behaviour.
            Pass ``orientation="signatures_by_samples"`` when the file already has
            signatures as rows and samples as columns. The returned table always
            follows the package's feature-by-sample contract (signatures × samples).

        Returns
        -------
        SignatureTable
            Exposure table with signatures as rows and samples as columns.

        Warns
        -----
        UserWarning
            If the SBS/DBS/ID labels sit on the axis that ``orientation`` says
            holds the samples. The file is still read as requested.
        """
        valid_orientations = {"signatures_by_samples", "samples_by_signatures"}
        if orientation not in valid_orientations:
            raise ValueError(
                f"orientation must be one of {sorted(valid_orientations)}; "
                f"got {orientation!r}."
            )
        df = pd.read_csv(file_path, sep="\t", index_col=0)
        if orientation == "samples_by_signatures":
            sample_axis, signature_axis = df.index, df.columns
            sample_axis_name, suggested = "rows", "signatures_by_samples"
        else:
            sample_axis, signature_axis = df.columns, df.index
            sample_axis_name, suggested = "columns", "samples_by_signatures"
        if _mostly_signature_names(sample_axis) and not _mostly_signature_names(
            signature_axis
        ):
            warnings.warn(
                f"The {sample_axis_name} of {str(file_path)!r} look like mutational "
                f"signatures (e.g. {[str(label) for label in sample_axis[:3]]}), but "
                f"orientation={orientation!r} reads them as samples, so the table "
                f"is probably transposed. Pass orientation={suggested!r}.",
                UserWarning,
                stacklevel=2,
            )
        if orientation == "samples_by_signatures":
            df = df.T
        return cls(df)
