"""
PivotTable Module

Extended pandas DataFrame for bioinformatics analysis with integrated metadata support.
Specifically designed for mutation analysis and genomic data visualization.
"""

from __future__ import annotations

import warnings
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

# Third-party imports
import numpy as np
import pandas as pd

from .._deprecation import deprecated_alias, warn_deprecated
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from typing_extensions import Self

# Import for lazy loading in property accessor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anndata

    from ..plot.PivotStatsPlot import PivotStatsPlot
    from .MAF import MAF
    from .ObservationMask import ObservationMask
    from .PairwiseMatrix import CooccurrenceMatrix, SimilarityMatrix
    from .SampleManifest import SampleManifest


def _coerce_metadata_frame(metadata: Any, arg_name: str) -> pd.DataFrame:
    """Accept a DataFrame or a *named* Series as metadata; fail loudly otherwise."""
    if isinstance(metadata, pd.Series):
        if metadata.name is None:
            raise ValueError(
                f"{arg_name} is an unnamed Series; give it a column name, e.g. "
                "series.rename('subtype'), or pass series.to_frame('subtype')."
            )
        return metadata.to_frame()
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError(
            f"{arg_name} must be a pandas DataFrame or named Series, "
            f"got {type(metadata).__name__}."
        )
    return metadata


def _metadata_mismatch_message(
    name: str, metadata_index: pd.Index, axis: pd.Index, axis_name: str, fix: str
) -> str:
    """Explain how a metadata index differs from the matrix axis it must mirror."""
    only_metadata = metadata_index.difference(axis)
    only_axis = axis.difference(metadata_index)
    if (
        only_metadata.empty
        and only_axis.empty
        and len(metadata_index) == len(axis)
        and metadata_index.is_unique
    ):
        return (
            f"{name} has the same IDs as the table's {axis_name} but in a different "
            f"order (first table IDs: {list(axis[:3])}; first metadata IDs: "
            f"{list(metadata_index[:3])}). Realign it by ID, e.g. `{fix}`; "
            "add_sample_metadata()/add_feature_metadata() do this automatically."
        )
    parts = [f"{name} index does not match the table's {axis_name}"]
    if not only_axis.empty:
        parts.append(
            f"{len(only_axis)} table ID(s) missing from {name}, e.g. "
            f"{list(only_axis[:3])}"
        )
    if not only_metadata.empty:
        parts.append(
            f"{len(only_metadata)} {name} ID(s) not in the table, e.g. "
            f"{list(only_metadata[:3])}"
        )
    if not metadata_index.is_unique:
        parts.append(f"{name} has duplicate IDs")
    return "; ".join(parts) + f". Realign it by ID, e.g. `{fix}`."


def _carry_inputs_attr(source, target) -> None:
    """Copy the source-file fingerprint (``attrs["pymaftools_inputs"]``, see
    :mod:`pymaftools.provenance`) from ``source`` to a derived ``target`` table.
    Metadata only; values are never touched."""
    source_attrs = getattr(source, "attrs", None)
    if source_attrs and "pymaftools_inputs" in source_attrs:
        target.attrs.setdefault("pymaftools_inputs", source_attrs["pymaftools_inputs"])


class PivotTable(pd.DataFrame):
    """
    Enhanced pandas DataFrame for bioinformatics analysis.

    A specialized DataFrame that maintains synchronized metadata for both
    features (rows, typically genes/mutations) and samples (columns).
    Designed for genomic data analysis with built-in support for mutation
    frequency calculations, statistical testing, and visualization.

    Attributes
    ----------
    feature_metadata : pd.DataFrame
        Metadata for features (genes/mutations/signatures), indexed by feature names.
    sample_metadata : pd.DataFrame
        Metadata for samples, indexed by sample names.

    Examples
    --------
    >>> # Create a PivotTable from mutation data
    >>> data = pd.DataFrame({'sample1': [True, False], 'sample2': [False, True]},
    ...                     index=['TP53', 'KRAS'])
    >>> table = PivotTable(data)
    >>> table.feature_metadata['freq'] = table.add_freq().feature_metadata['freq']
    """

    # Store metadata attribute names for pandas inheritance
    _metadata: List[str] = [
        "feature_metadata",
        "sample_metadata",
        "observation_mask",
        "sample_manifest",
    ]

    # Registry of PivotTable subclasses keyed by class name. Populated
    # automatically via __init_subclass__ so that Cohort.read_h5 can
    # restore the correct concrete type from a serialized table.
    _subclass_registry: dict[str, type] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        PivotTable._subclass_registry[cls.__name__] = cls

    def __init__(self, data: Any = None, *args: Any, **kwargs: Any) -> None:
        """
        Initialize PivotTable with data and metadata.

        If data is a PivotTable with existing metadata, preserve the metadata.
        Otherwise, initialize empty metadata DataFrames.

        Parameters
        ----------
        data : array-like, dict, or DataFrame
            Data to initialize the PivotTable.
        *args, **kwargs
            Additional arguments passed to pandas DataFrame constructor.
        """
        super().__init__(data, *args, **kwargs)
        _carry_inputs_attr(data, self)

        # Check if data is a PivotTable with existing metadata
        if hasattr(data, "feature_metadata") and hasattr(data, "sample_metadata"):
            # Preserve metadata from source PivotTable, but reindex to match new structure
            self.feature_metadata = data.feature_metadata.reindex(
                self.index, fill_value=pd.NA
            ).copy()
            self.sample_metadata = data.sample_metadata.reindex(
                self.columns, fill_value=pd.NA
            ).copy()
        else:
            # Initialize empty metadata DataFrames with matching indices
            self.feature_metadata: pd.DataFrame = pd.DataFrame(index=self.index)
            self.sample_metadata: pd.DataFrame = pd.DataFrame(index=self.columns)

        self.observation_mask: ObservationMask | None = None
        self.sample_manifest: SampleManifest | None = None
        if getattr(data, "observation_mask", None) is not None:
            self.observation_mask = data.observation_mask.reindex(
                features=self.index,
                samples=self.columns,
            )
        if getattr(data, "sample_manifest", None) is not None:
            self.sample_manifest = data.sample_manifest.copy()

    def info(self) -> str:
        """Return a summary string of the PivotTable structure."""
        n_samples = len(self.columns)
        n_features = len(self.index)

        lines = [f"PivotTable(samples={n_samples}, features={n_features})"]

        # Sample metadata info
        if hasattr(self, "sample_metadata") and self.sample_metadata is not None:
            sm_cols = self.sample_metadata.columns.tolist()
            n_sm_cols = len(sm_cols)
            if n_sm_cols > 5:
                cols_str = str(sm_cols[:5])[:-1] + ", ...]"
            else:
                cols_str = str(sm_cols)
            lines.append(f"├── sample_metadata: {cols_str}  ({n_sm_cols} columns)")
        else:
            lines.append("├── sample_metadata: None")

        # Feature metadata info
        if hasattr(self, "feature_metadata") and self.feature_metadata is not None:
            fm_cols = self.feature_metadata.columns.tolist()
            n_fm_cols = len(fm_cols)
            if n_fm_cols > 5:
                cols_str = str(fm_cols[:5])[:-1] + ", ...]"
            else:
                cols_str = str(fm_cols)
            lines.append(f"├── feature_metadata: {cols_str}  ({n_fm_cols} columns)")
        else:
            lines.append("├── feature_metadata: None")

        # Data info
        dtype_str = str(self.values.dtype) if self.size > 0 else "empty"
        nan_count = self.isna().sum().sum()
        lines.append(f"└── data: {dtype_str}, NaN count: {nan_count}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return DataFrame repr with PivotTable info appended."""
        df_repr = super().__repr__()
        return f"{df_repr}\n\n{self.info()}"

    @property
    def _constructor(self):
        def _new_constructor(*args, **kwargs):
            obj = self.__class__(*args, **kwargs)  # 支援子類別
            obj._copy_metadata(self)
            obj._validate_metadata()
            return obj

        return _new_constructor

    def _copy_metadata(self, source):
        """Safely copy metadata attributes from another object."""
        _carry_inputs_attr(source, self)
        for attr in self._metadata:
            if hasattr(source, attr):
                source_val = getattr(source, attr)
                if source_val is not None and not getattr(source_val, "empty", False):
                    # Reindex metadata to match current object structure
                    if attr == "feature_metadata":
                        # Match feature_metadata to current index
                        setattr(
                            self, attr, source_val.reindex(self.index, fill_value=pd.NA)
                        )
                    elif attr == "sample_metadata":
                        # Match sample_metadata to current columns
                        setattr(
                            self,
                            attr,
                            source_val.reindex(self.columns, fill_value=pd.NA),
                        )
                    elif attr == "observation_mask":
                        source_frame = source_val.to_frame()
                        if (
                            self.index.isin(source_frame.index).all()
                            and self.columns.isin(source_frame.columns).all()
                        ):
                            setattr(
                                self,
                                attr,
                                source_val.reindex(
                                    features=self.index,
                                    samples=self.columns,
                                ),
                            )
                        else:
                            setattr(self, attr, None)
                    elif attr == "sample_manifest":
                        if self.columns.isin(source_val.eligible_samples).all():
                            setattr(self, attr, source_val.copy())
                        else:
                            setattr(self, attr, None)
                    else:
                        setattr(
                            self,
                            attr,
                            source_val.copy()
                            if hasattr(source_val, "copy")
                            else source_val,
                        )
                elif attr in {"observation_mask", "sample_manifest"}:
                    setattr(self, attr, None)
                elif attr not in {"feature_metadata", "sample_metadata"}:
                    setattr(self, attr, source_val)

    def _carry_subclass_metadata(self, target: "PivotTable") -> None:
        """Propagate subclass-specific scalar ``_metadata`` fields (e.g. ``_value_scale``)."""
        if type(target) is not type(self):
            return
        base_attrs = {
            "feature_metadata",
            "sample_metadata",
            "observation_mask",
            "sample_manifest",
        }
        for attr in self._metadata:
            if attr not in base_attrs and hasattr(self, attr):
                val = getattr(self, attr)
                setattr(target, attr, val.copy() if hasattr(val, "copy") else val)

    @property
    def plot(self) -> "PivotStatsPlot":
        """
        Access plotting functionality for the PivotTable.

        Returns
        -------
        PivotStatsPlot
            Plotting interface: statistical plots (PCA, boxplots) plus an
            ``oncoplot()`` entry point for the composite oncoplot.

        Examples
        --------
        >>> # PCA plot colored by subtype
        >>> pivot_table.plot.pca(color_col="subtype")

        >>> # Boxplot with statistical annotations
        >>> pivot_table.plot.boxplot(
        ...     test_col="TMB",
        ...     group_col="subtype"
        ... )

        >>> # Composite oncoplot via the same accessor
        >>> pivot_table.plot.oncoplot(figsize=(15, 10)).main().add_freq().render()
        """
        # Lazy import to avoid circular dependencies
        from ..plot.PivotStatsPlot import PivotStatsPlot

        return PivotStatsPlot(self)

    def _validate_metadata(self) -> None:
        """Validate that metadata indices match DataFrame structure."""
        if not self.feature_metadata.index.equals(self.index):
            raise ValueError(
                _metadata_mismatch_message(
                    "feature_metadata",
                    self.feature_metadata.index,
                    self.index,
                    "index (features)",
                    "table.feature_metadata = "
                    "table.feature_metadata.reindex(table.index)",
                )
            )

        if not self.sample_metadata.index.equals(self.columns):
            raise ValueError(
                _metadata_mismatch_message(
                    "sample_metadata",
                    self.sample_metadata.index,
                    self.columns,
                    "columns (samples)",
                    "table.sample_metadata = "
                    "table.sample_metadata.reindex(table.columns)",
                )
            )

        if self.observation_mask is not None:
            self.observation_mask.validate_for(self)

        if self.sample_manifest is not None:
            unknown = self.columns.difference(self.sample_manifest.eligible_samples)
            if not unknown.empty:
                raise ValueError(
                    "PivotTable contains sample(s) outside the eligible "
                    f"SampleManifest universe: {unknown.tolist()}."
                )

    def with_scientific_context(
        self,
        *,
        sample_manifest: "SampleManifest | None" = None,
        observation_mask: "ObservationMask | None" = None,
    ) -> Self:
        """Attach validated sample-universe and observation-state contracts."""
        from .ObservationMask import ObservationMask
        from .SampleManifest import SampleManifest

        if sample_manifest is not None and not isinstance(
            sample_manifest, SampleManifest
        ):
            raise TypeError("sample_manifest must be a SampleManifest.")
        if observation_mask is not None and not isinstance(
            observation_mask, ObservationMask
        ):
            raise TypeError("observation_mask must be an ObservationMask.")

        table = self.copy()
        table.sample_manifest = (
            None if sample_manifest is None else sample_manifest.copy()
        )
        table.observation_mask = (
            None if observation_mask is None else observation_mask.copy()
        )
        table._validate_metadata()
        return table

    def rename_index_and_columns(
        self, index_name: str = "feature", columns_name: str = "sample"
    ) -> "PivotTable":
        """
        Rename the index and columns of the PivotTable.

        Parameters
        ----------
        index_name : str, default "feature"
            New name for the index (features).
        columns_name : str, default "sample"
            New name for the columns (samples).

        Returns
        -------
        PivotTable
            PivotTable with renamed index and columns.
        """
        table = self.copy()
        table.index.name = index_name
        table.columns.name = columns_name
        table.feature_metadata.index.name = index_name
        table.sample_metadata.index.name = columns_name
        return table

    def to_sqlite(self, db_path: str) -> None:
        """
        Save PivotTable to SQLite database format.

        .. deprecated:: 0.5.0
            Use :meth:`to_h5` instead. SQLite has a practical limit of about
            2,000 columns and is unsuitable for high-dimensional omics tables.

        Parameters
        ----------
        db_path : str
            Path to the SQLite database file.
        """
        from . import pivot_io

        warn_deprecated(
            "PivotTable.to_sqlite()",
            "PivotTable.to_h5()",
            "SQLite cannot reliably store high-dimensional omics matrices.",
        )
        pivot_io.to_sqlite(self, db_path)

    def to_h5(
        self,
        h5_path: str | Path,
        *,
        complib: str = "zlib",
        complevel: int = 9,
    ) -> None:
        """
        Save PivotTable to HDF5 format.

        Parameters
        ----------
        h5_path : str or pathlib.Path
            Path to the output HDF5 file.
        complib : str, default "zlib"
            Compression library passed to ``pandas.HDFStore``.
        complevel : int, default 9
            Compression level passed to ``pandas.HDFStore``.
        """
        from . import pivot_io

        pivot_io.to_h5(self, h5_path, complib=complib, complevel=complevel)

    @classmethod
    def read_sqlite(cls, db_path: str) -> "PivotTable":
        """
        Load PivotTable from SQLite database format.

        .. deprecated:: 0.5.0
            Use :meth:`read_h5` instead.

        Parameters
        ----------
        db_path : str
            Path to the SQLite database file.

        Returns
        -------
        PivotTable
            Loaded PivotTable with metadata.
        """
        from . import pivot_io

        warn_deprecated("PivotTable.read_sqlite()", "PivotTable.read_h5()")
        return pivot_io.read_sqlite(cls, db_path)

    @classmethod
    def read_h5(cls, h5_path: str | Path) -> "PivotTable":
        """
        Load PivotTable from HDF5 format.

        Parameters
        ----------
        h5_path : str or pathlib.Path
            Path to the HDF5 file.

        Returns
        -------
        PivotTable
            Loaded PivotTable with metadata.
        """
        from . import pivot_io

        return pivot_io.read_h5(cls, PivotTable, h5_path)

    @classmethod
    def read_tsv(
        cls,
        path: str | Path,
        *,
        sep: str = "\t",
        index_col: int | str = 0,
        **read_csv_kwargs: Any,
    ) -> Self:
        """
        Load a feature x sample text matrix (rows = genes, columns = samples).

        Call it on the class you want back, e.g.
        ``SmallVariationTable.read_tsv("mutation.tsv")``. Text cells
        ``False``/``True`` (also lower and upper case) become real booleans, so
        wild-type cells are never counted as mutated.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the text file; compressed files work as in pandas.
        sep : str, default tab
            Column separator.
        index_col : int or str, default 0
            Column holding the feature IDs.
        **read_csv_kwargs
            Passed to :func:`pandas.read_csv`.

        Returns
        -------
        PivotTable
            Table of the calling class with empty metadata.

        Raises
        ------
        ValueError
            If no sample columns are found, usually because of a wrong ``sep``.

        Examples
        --------
        >>> mutations = SmallVariationTable.read_tsv("mutation.tsv")
        >>> expression = ExpressionTable.read_tsv("expression.csv", sep=",")
        """
        from . import pivot_io

        return pivot_io.read_tsv(
            cls, path, sep=sep, index_col=index_col, **read_csv_kwargs
        )

    # ------------------------------------------------------------------ #
    #  AnnData interoperability
    # ------------------------------------------------------------------ #

    def to_anndata(self, **kwargs: Any) -> "anndata.AnnData":
        """
        Convert PivotTable to an AnnData object.

        AnnData convention is observations (samples) × variables (features),
        so the data matrix is transposed.  ``sample_metadata`` maps to
        ``adata.obs`` and ``feature_metadata`` maps to ``adata.var``.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments passed to ``anndata.AnnData()``.

        Returns
        -------
        anndata.AnnData
            AnnData object with ``.obs``, ``.var`` populated from metadata.

        Examples
        --------
        >>> adata = table.to_anndata()
        >>> adata.obs  # sample_metadata
        >>> adata.var  # feature_metadata
        """
        from . import pivot_io

        return pivot_io.to_anndata(self, **kwargs)

    @classmethod
    def from_anndata(cls, adata: "anndata.AnnData") -> "PivotTable":
        """
        Create a PivotTable from an AnnData object.

        Parameters
        ----------
        adata : anndata.AnnData
            AnnData object. ``adata.X`` is transposed back to
            features × samples layout.

        Returns
        -------
        PivotTable
            PivotTable with metadata from ``adata.obs`` / ``adata.var``.

        Examples
        --------
        >>> table = PivotTable.from_anndata(adata)
        """
        from . import pivot_io

        return pivot_io.from_anndata(cls, adata)

    def to_hierarchical_clustering(
        self, method: str = "ward", metric: str = "euclidean"
    ) -> Dict[str, np.ndarray]:
        """
        Perform hierarchical clustering on both features and samples.

        Computes hierarchical clustering linkage matrices for both the feature
        dimension (genes/mutations) and sample dimension using scipy's linkage
        function. This enables creation of dendrograms and clustermaps for
        data visualization and pattern discovery.

        Parameters
        ----------
        method : str, default 'ward'
            Linkage algorithm to use. Options include:

            - 'ward': Minimizes within-cluster variance (requires euclidean metric)
            - 'single': Nearest point algorithm
            - 'complete': Farthest point algorithm
            - 'average': UPGMA algorithm
            - 'weighted': WPGMA algorithm
            - 'centroid': UPGMC algorithm
            - 'median': WPGMC algorithm

        metric : str, default 'euclidean'
            Distance metric for clustering. Common options:

            - 'euclidean': Standard Euclidean distance
            - 'manhattan': L1 distance
            - 'cosine': Cosine distance
            - 'correlation': Correlation distance
            - 'hamming': Hamming distance (for binary data)
            - 'jaccard': Jaccard distance (for binary data)

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing linkage matrices:

            - 'gene_linkage' : np.ndarray of shape (n_features-1, 4)
                Linkage matrix for features (genes), where each row represents
                a merge operation in the clustering tree
            - 'sample_linkage' : np.ndarray of shape (n_samples-1, 4)
                Linkage matrix for samples, where each row represents
                a merge operation in the clustering tree

        Notes
        -----
        The linkage matrices returned follow scipy's format where each row
        contains [cluster1_id, cluster2_id, distance, cluster_size].

        For binary mutation data, consider using 'hamming' or 'jaccard' metrics.
        The 'ward' method works only with 'euclidean' metric.

        Examples
        --------
        >>> # Basic hierarchical clustering
        >>> clustering = pivot_table.to_hierarchical_clustering()
        >>> gene_linkage = clustering['gene_linkage']
        >>> sample_linkage = clustering['sample_linkage']

        >>> # Using Jaccard distance for binary mutation data
        >>> clustering = pivot_table.to_hierarchical_clustering(
        ...     method='average',
        ...     metric='jaccard'
        ... )

        >>> # Create dendrogram from results
        >>> from scipy.cluster.hierarchy import dendrogram
        >>> import matplotlib.pyplot as plt
        >>>
        >>> plt.figure(figsize=(10, 6))
        >>> dendrogram(clustering['gene_linkage'])
        >>> plt.title('Gene Clustering Dendrogram')
        >>> plt.show()

        See Also
        --------
        scipy.cluster.hierarchy.linkage : The underlying clustering function
        scipy.cluster.hierarchy.dendrogram : For visualizing clustering results
        seaborn.clustermap : For creating clustered heatmaps
        """
        from scipy.cluster.hierarchy import linkage

        # Feature clustering (genes/mutations along rows)
        gene_linkage = linkage(self.values, method=method, metric=metric)

        # Sample clustering (samples along columns, so transpose data)
        sample_linkage = linkage(self.values.T, method=method, metric=metric)

        return {"gene_linkage": gene_linkage, "sample_linkage": sample_linkage}

    def copy(self, deep: bool = True) -> "PivotTable":
        """
        Make a copy of this object's indices and data.

        Creates a deep or shallow copy of the PivotTable and its associated
        feature_metadata and sample_metadata.

        Parameters
        ----------
        deep : bool, default True
            Whether to make a deep copy or shallow copy.

        Returns
        -------
        PivotTable
            Copy of the PivotTable with preserved metadata.

        Examples
        --------
        >>> pivot_copy = pivot_table.copy()
        >>> pivot_shallow = pivot_table.copy(deep=False)

        See Also
        --------
        pandas.DataFrame.copy : The underlying pandas copy method.
        """
        pivot_table = super().copy(deep=deep)
        pivot_table.feature_metadata = self.feature_metadata.copy(deep=deep)
        pivot_table.sample_metadata = self.sample_metadata.copy(deep=deep)
        pivot_table.observation_mask = (
            None if self.observation_mask is None else self.observation_mask.copy()
        )
        pivot_table.sample_manifest = (
            None if self.sample_manifest is None else self.sample_manifest.copy()
        )
        self._carry_subclass_metadata(pivot_table)
        return pivot_table

    @classmethod
    def _from_dataframe(
        cls,
        df: pd.DataFrame,
        feature_meta_src: pd.DataFrame,
        sample_meta_src: pd.DataFrame,
        *,
        feature_fill: Any = np.nan,
        sample_fill: Any = np.nan,
        observation_mask: "ObservationMask | None" = None,
        sample_manifest: "SampleManifest | None" = None,
    ) -> "PivotTable":
        """
        Create a PivotTable from a DataFrame with synchronized metadata.

        This is an internal method used to construct PivotTable objects
        with properly aligned feature and sample metadata.

        Parameters
        ----------
        df : pd.DataFrame
            The main data DataFrame to wrap as PivotTable.
        feature_meta_src : pd.DataFrame
            Source DataFrame for feature metadata.
        sample_meta_src : pd.DataFrame
            Source DataFrame for sample metadata.
        feature_fill : scalar, default np.nan
            Value to use for missing values when reindexing feature metadata.
        sample_fill : scalar, default np.nan
            Value to use for missing values when reindexing sample metadata.

        Returns
        -------
        PivotTable
            New PivotTable with synchronized metadata.

        Notes
        -----
        This method automatically reindexes the metadata DataFrames to match
        the indices of the input DataFrame, filling missing values as specified.
        """
        new = cls(df)
        new.feature_metadata = feature_meta_src.reindex(
            df.index, fill_value=feature_fill
        )
        new.sample_metadata = sample_meta_src.reindex(
            df.columns, fill_value=sample_fill
        )
        new.observation_mask = (
            None
            if observation_mask is None
            else observation_mask.reindex(features=df.index, samples=df.columns)
        )
        new.sample_manifest = (
            None if sample_manifest is None else sample_manifest.copy()
        )
        new._validate_metadata()
        return new

    def __getitem__(
        self, key: Union[str, List, Tuple, slice, pd.Series, Callable]
    ) -> "PivotTable":
        """
        Enhanced indexing support for PivotTable.

        Always returns a PivotTable object with preserved metadata, regardless
        of the indexing operation performed. Supports multiple indexing patterns
        including boolean Series and 2D indexing.

        Parameters
        ----------
        key : str, list, tuple, slice, pd.Series, or callable
            Index specification. Can be:

            - str : Single column name
                Example: ``tbl["gene1"]``
            - list : Multiple column names
                Example: ``tbl[["gene1", "gene2"]]``
            - tuple : (row_selector, column_selector) for 2D indexing
                Example: ``tbl[["sample1", "sample2"], ["gene1", "gene2"]]``
            - slice : Row or column slice
                Example: ``tbl[:10]`` or ``tbl[:, :5]``
            - pd.Series (bool) : Boolean mask for selection
                Example: ``tbl[high_expression_mask]``
            - callable : Function for conditional selection
                Example: ``tbl[lambda x: x > 0.5]``

        Returns
        -------
        PivotTable
            Always returns a PivotTable with corresponding feature_metadata
            and sample_metadata preserved. Scalar results and Series are
            automatically converted to single-element DataFrames.

        Notes
        -----
        All results are wrapped as PivotTable objects to maintain consistency:

        - Scalar values become 1x1 PivotTable
        - Series become single-row or single-column PivotTable
        - DataFrames maintain their structure as PivotTable

        The metadata (feature_metadata and sample_metadata) are automatically
        synchronized with the resulting data selection.

        Examples
        --------
        >>> # Single column selection
        >>> gene_data = pivot_table["TP53"]

        >>> # Multiple column selection
        >>> oncogenes = pivot_table[["TP53", "KRAS", "EGFR"]]

        >>> # 2D indexing
        >>> subset = pivot_table[["sample1", "sample2"], ["gene1", "gene2"]]

        >>> # Boolean indexing
        >>> high_freq = pivot_table.feature_metadata["freq"] > 0.1
        >>> frequent_genes = pivot_table[high_freq, :]
        """
        if isinstance(key, tuple) and len(key) == 2:
            # Handle 2D indexing: tbl[row_sel, col_sel]
            row_sel, col_sel = key
            result = super().loc[row_sel, col_sel]
        else:
            # Handle 1D indexing: tbl["col"] or tbl[["col1", "col2"]]
            result = super().__getitem__(key)

        # Convert scalar results to DataFrame for consistency
        if np.isscalar(result):
            # Handle scalar selection: tbl["row1", "col1"]
            result = pd.DataFrame({col_sel: [result]}, index=[row_sel])

        # Convert Series to DataFrame for consistency
        if isinstance(result, pd.Series):
            if result.name in self.columns:
                # Column selection: convert to n × 1 DataFrame
                result = result.to_frame()
            else:
                # Row selection: convert to 1 × n DataFrame
                result = result.to_frame().T

        # Always wrap as PivotTable with metadata
        new = self._from_dataframe(
            result,
            self.feature_metadata,
            self.sample_metadata,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )
        _carry_inputs_attr(self, new)
        self._carry_subclass_metadata(new)
        return new

    def subset(
        self,
        *,
        features: Optional[Union[List, pd.Index, pd.Series, slice]] = None,
        samples: Optional[Union[List, pd.Index, pd.Series, slice]] = None,
        errors: Literal["raise", "ignore"] = "raise",
    ) -> Self:
        """
        Subset PivotTable by features and/or samples.

        This method provides a convenient interface for selecting specific
        features (rows) and samples (columns) from the PivotTable while
        preserving metadata alignment.

        Parameters
        ----------
        features : list, pd.Index, pd.Series, or slice, optional
            Features (rows) to select. Can be:

            - list of str : Feature names to select
                Example: ``["TP53", "KRAS", "EGFR"]``
            - pd.Index : Feature index to select
                Example: ``pd.Index(["TP53", "KRAS"])``
            - pd.Series (bool) : Boolean mask for feature selection
                Example: ``pivot_table.feature_metadata["freq"] > 0.1``
            - slice : Slice object for feature selection
                Example: ``slice(None, 10)`` for first 10 features
            - None : Select all features (default)

        samples : list, pd.Index, pd.Series, or slice, optional
            Samples (columns) to select. Can be:

            - list of str : Sample names to select
                Example: ``["sample1", "sample2", "sample3"]``
            - pd.Index : Sample index to select
                Example: ``pd.Index(["sample1", "sample2"])``
            - pd.Series (bool) : Boolean mask for sample selection
                Example: ``pivot_table.sample_metadata["subtype"] == "LUAD"``
            - slice : Slice object for sample selection
                Example: ``slice(None, 20)`` for first 20 samples
            - None : Select all samples (default)

        errors : {"raise", "ignore"}, default "raise"
            How to handle missing labels in ``features`` or ``samples``.
            Use ``"raise"`` to detect unexpected labels, or ``"ignore"``
            to silently drop labels that are not present.

        Returns
        -------
        Self
            Subset of the same type with synchronized metadata.

        Notes
        -----
        By default, this method validates that requested labels exist in the
        PivotTable and raises an error when they do not. Set ``errors="ignore"``
        to use inner join behavior that silently drops missing labels. For outer
        join behavior that includes missing labels with NaN values, use the
        ``reindex`` method.

        Examples
        --------
        >>> # Select specific genes and samples
        >>> subset = pivot_table.subset(
        ...     features=["TP53", "KRAS"],
        ...     samples=["sample1", "sample2"]
        ... )

        >>> # Select high-frequency mutations
        >>> high_freq = pivot_table.feature_metadata["freq"] > 0.1
        >>> frequent_mutations = pivot_table.subset(features=high_freq)

        >>> # Select samples by subtype
        >>> luad_samples = pivot_table.sample_metadata["subtype"] == "LUAD"
        >>> luad_data = pivot_table.subset(samples=luad_samples)

        The metadata is subset based on the DataFrame's index (features)
        and columns (samples). Missing indices in metadata will result
        in NaN values in the new PivotTable's metadata.

        See Also
        --------
        PivotTable.reindex : For outer join behavior with missing labels.
        PivotTable.__getitem__ : For direct indexing operations.
        """
        if errors not in {"raise", "ignore"}:
            raise ValueError("errors must be either 'raise' or 'ignore'")

        def _validate_axis_labels(
            labels: Union[List, pd.Index], available: pd.Index, axis_name: str
        ) -> Union[List, pd.Index]:
            if errors == "ignore":
                if isinstance(labels, list):
                    return [label for label in labels if label in available]
                return labels.intersection(available)

            missing = [label for label in labels if label not in available]
            if missing:
                missing_str = ", ".join(map(str, missing[:10]))
                if len(missing) > 10:
                    missing_str += ", ..."
                candidates = [str(label) for label in available]
                close = [
                    match
                    for label in missing[:3]
                    for match in get_close_matches(str(label), candidates)
                ]
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                axis_attribute = "index" if axis_name == "feature" else "columns"
                raise KeyError(
                    f"Unknown {axis_name} labels: {missing_str}.{hint} See "
                    f"table.{axis_attribute} for valid labels, or pass "
                    "errors='ignore' to skip unknown ones."
                )
            return labels

        if features is None:
            features = slice(None)
        elif isinstance(features, pd.Index):
            features = _validate_axis_labels(features, self.index, "feature")
        elif isinstance(features, list):
            features = _validate_axis_labels(features, self.index, "feature")

        if samples is None:
            samples = slice(None)
        elif isinstance(samples, pd.Index):
            samples = _validate_axis_labels(samples, self.columns, "sample")
        elif isinstance(samples, list):
            samples = _validate_axis_labels(samples, self.columns, "sample")

        result = self[features, samples]
        if type(result) is not type(self):
            result = type(self)._from_dataframe(
                result,
                result.feature_metadata,
                result.sample_metadata,
                observation_mask=result.observation_mask,
                sample_manifest=result.sample_manifest,
            )
            self._carry_subclass_metadata(result)
        return result

    def reindex(
        self,
        index: Optional[Union[List, pd.Index]] = None,
        columns: Optional[Union[List, pd.Index]] = None,
        *args: Any,
        fill_value: Any = np.nan,
        feature_fill_value: Any = np.nan,
        sample_fill_value: Any = np.nan,
        **kwargs: Any,
    ) -> "PivotTable":
        """
        Conform PivotTable to new index and/or columns with synchronized metadata.

        This method extends pandas DataFrame.reindex to also reindex the
        associated feature_metadata and sample_metadata, maintaining consistency
        across all components of the PivotTable.

        Parameters
        ----------
        index : array-like, optional
            New labels for the rows. If None, use existing index.
        columns : array-like, optional
            New labels for the columns. If None, use existing columns.
        *args
            Additional positional arguments passed to pandas.DataFrame.reindex.
        fill_value : scalar, default np.nan
            Value to use for missing values in the main DataFrame.
        feature_fill_value : scalar, default np.nan
            Value to use for missing values when reindexing feature_metadata.
        sample_fill_value : scalar, default np.nan
            Value to use for missing values when reindexing sample_metadata.
        **kwargs
            Additional keyword arguments passed to pandas.DataFrame.reindex.

        Returns
        -------
        PivotTable
            Reindexed PivotTable with synchronized metadata.

        Notes
        -----
        Unlike the ``subset`` method which uses inner join behavior, this method
        uses outer join behavior and will include missing labels filled with
        the specified fill values.

        The metadata DataFrames are automatically reindexed to match the new
        structure of the main DataFrame.

        Examples
        --------
        >>> # Reindex with new features, filling missing with 0
        >>> new_features = ["TP53", "KRAS", "NEW_GENE"]
        >>> reindexed = pivot_table.reindex(
        ...     index=new_features,
        ...     fill_value=0,
        ...     feature_fill_value="Unknown"
        ... )

        >>> # Reindex with new samples
        >>> new_samples = ["sample1", "sample2", "new_sample"]
        >>> reindexed = pivot_table.reindex(
        ...     columns=new_samples,
        ...     sample_fill_value="Missing"
        ... )

        >>> # Reindex both dimensions
        >>> reindexed = pivot_table.reindex(
        ...     index=new_features,
        ...     columns=new_samples,
        ...     fill_value=np.nan
        ... )

        See Also
        --------
        pandas.DataFrame.reindex : The underlying pandas reindex method.
        PivotTable.subset : For inner join behavior.
        """
        reindexed_df = super().reindex(
            index=index,
            columns=columns,
            *args,
            fill_value=fill_value,
            **kwargs,
        )

        new = self._from_dataframe(
            reindexed_df,
            self.feature_metadata,
            self.sample_metadata,
            feature_fill=feature_fill_value,
            sample_fill=sample_fill_value,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )
        _carry_inputs_attr(self, new)
        self._carry_subclass_metadata(new)
        return new

    @staticmethod
    def merge(
        tables: List["PivotTable"],
        fill_value: Any = np.nan,
        feature_fill_value: Any = np.nan,
        sample_fill_value: Any = np.nan,
        join: Literal["inner", "outer"] = "outer",
    ) -> "PivotTable":
        """
        Merge multiple PivotTables into a single PivotTable.

        Concatenates multiple PivotTable objects along the sample axis (columns)
        and aligns features (rows) according to the selected join strategy.
        Metadata (feature_metadata and sample_metadata) is automatically
        synchronized with the resulting data matrix.

        Parameters
        ----------
        tables : List[PivotTable]
            List of PivotTable objects to merge. All should have compatible structure.
        fill_value : scalar, default np.nan
            Value to use for missing values in the main data matrix after merging.
        feature_fill_value : scalar, default np.nan
            Value to use for missing values when reindexing feature_metadata.
        sample_fill_value : scalar, default np.nan
            Value to use for missing values when reindexing sample_metadata.
        join : {'inner', 'outer'}, default 'outer'
            Strategy for aligning features (rows) across tables:
            - 'inner': Keep only features shared by all tables.
            - 'outer': Keep all features from all tables (union).

            Note: samples (columns) are always unioned.

        Returns
        -------
        PivotTable
            A new PivotTable with:
            - Merged data matrix
            - Reindexed feature and sample metadata
            - Missing values filled with specified defaults

        Raises
        ------
        ValueError
            If `join` is not 'inner' or 'outer'.
        ValueError
            If sample (column) names overlap across tables.

        Examples
        --------
        >>> # Outer merge (default): keeps all features
        >>> merged = PivotTable.merge([table_A, table_B])

        >>> # Inner merge: keeps only shared features
        >>> merged = PivotTable.merge([table_A, table_B], join='inner')

        >>> # Fill missing values with 0
        >>> merged = PivotTable.merge([table_A, table_B], fill_value=0)
        """
        from .VariantClassCountTable import VariantClassCountTable

        if any(isinstance(table, VariantClassCountTable) for table in tables):
            raise TypeError(
                "PivotTable.merge() would turn VariantClassCountTable codes "
                "into floats. Use VariantClassCountTable.merge(tables), which "
                "keeps uint64 codes and requires every input to be a "
                "VariantClassCountTable."
            )
        return PivotTable._merge(
            tables,
            fill_value=fill_value,
            feature_fill_value=feature_fill_value,
            sample_fill_value=sample_fill_value,
            join=join,
        )

    def _merge_frame(self, features: pd.Index) -> pd.DataFrame:
        """Data block for :meth:`merge`, aligned to ``features`` (gaps are NaN)."""
        frame = pd.DataFrame(self)
        if frame.index.equals(features):
            return frame
        return frame.reindex(index=features)

    @staticmethod
    def _merge(
        tables: List["PivotTable"],
        fill_value: Any,
        feature_fill_value: Any,
        sample_fill_value: Any,
        join: Literal["inner", "outer"],
    ) -> "PivotTable":
        """Body of :meth:`merge`, shared with ``VariantClassCountTable.merge``."""
        if join not in {"inner", "outer"}:
            raise ValueError("join must be either 'inner' or 'outer'.")
        if not tables:
            raise ValueError("tables must contain at least one PivotTable.")

        masks = [table.observation_mask for table in tables]
        manifests = [table.sample_manifest for table in tables]
        if any(mask is not None for mask in masks) and not all(
            mask is not None for mask in masks
        ):
            raise ValueError("Cannot merge tables with mixed ObservationMask coverage.")
        if any(manifest is not None for manifest in manifests) and not all(
            manifest is not None for manifest in manifests
        ):
            raise ValueError("Cannot merge tables with mixed SampleManifest coverage.")

        # Step 1: merge main data (along sample axis). Each table aligns its own
        # rows to the union first, so a subclass can fill gaps without NaN.
        feature_union = pd.concat(
            [pd.DataFrame(index=table.index) for table in tables], axis=1
        ).index
        merged_data = pd.concat(
            [table._merge_frame(feature_union) for table in tables], axis=1
        )

        if not merged_data.columns.is_unique:
            duplicated = merged_data.columns[merged_data.columns.duplicated()].tolist()
            raise ValueError(
                f"Merged PivotTable has duplicate sample names: {duplicated}. "
                f"Please ensure sample names are unique across tables."
            )

        # Step 2: merge metadata before trimming
        merged_sample_meta = pd.concat([t.sample_metadata for t in tables], axis=0)
        merged_feature_meta = pd.concat([t.feature_metadata for t in tables], axis=0)
        merged_feature_meta = merged_feature_meta[
            ~merged_feature_meta.index.duplicated(keep="first")
        ]
        # Step 3: determine features to keep
        if join == "inner":
            features = sorted(set.intersection(*(set(t.index) for t in tables)))
        else:
            features = merged_data.index

        samples = merged_data.columns  # always union of all samples

        # Step 4: create merged PivotTable and align metadata
        merged = PivotTable(merged_data.fillna(fill_value))
        merged.feature_metadata = merged_feature_meta.fillna(
            feature_fill_value
        ).infer_objects(copy=False)
        merged.sample_metadata = merged_sample_meta.fillna(
            sample_fill_value
        ).infer_objects(copy=False)
        merged = merged.reindex(
            index=features,
            columns=samples,
            fill_value=fill_value,
            feature_fill_value=feature_fill_value,
            sample_fill_value=sample_fill_value,
        )

        merged_mask = None
        if all(mask is not None for mask in masks):
            from .ObservationMask import ObservationMask

            mask_frame = pd.concat(
                [
                    mask.to_frame().reindex(index=features, fill_value=False)
                    for mask in masks
                ],
                axis=1,
            ).reindex(index=features, columns=samples, fill_value=False)
            merged_mask = ObservationMask(mask_frame)

        merged_manifest = None
        if all(manifest is not None for manifest in manifests):
            from .SampleManifest import SampleManifest

            manifest_frame = pd.concat(
                [manifest.to_frame() for manifest in manifests], axis=0
            )
            duplicate_ids = manifest_frame.index[
                manifest_frame.index.duplicated(keep=False)
            ].unique()
            for sample_id in duplicate_ids:
                rows = manifest_frame.loc[[sample_id]]
                first = rows.iloc[0]
                equal = rows.eq(first) | (rows.isna() & first.isna())
                if not equal.all(axis=None):
                    raise ValueError(
                        f"Conflicting SampleManifest rows for sample '{sample_id}'."
                    )
            manifest_frame = manifest_frame.loc[
                ~manifest_frame.index.duplicated(keep="first")
            ]
            merged_manifest = SampleManifest(manifest_frame)

        if merged_mask is not None or merged_manifest is not None:
            merged = merged.with_scientific_context(
                sample_manifest=merged_manifest,
                observation_mask=merged_mask,
            )

        return merged

    def calculate_TMB(self, *args: Any, **kwargs: Any) -> "PivotTable":
        """Deprecated alias for :meth:`calculate_tmb`."""
        warn_deprecated("PivotTable.calculate_TMB()", "PivotTable.calculate_tmb()")
        return self.calculate_tmb(*args, **kwargs)

    def calculate_tmb(
        self,
        default_capture_size: float = 40,
        group_col: str = "subtype",
        capture_size_dict: Optional[Dict[str, float]] = None,
    ) -> "PivotTable":
        """
        Compute a legacy normalized mutation count per sample.

        .. deprecated:: 0.6.0
            This convenience method cannot audit event filters or callable
            territory and must not be used for comparable scientific TMB.
            Use :meth:`MAF.calculate_tmb_audit` with a ``SampleManifest``.

        TMB is ``mutations_count / capture_size`` (mutations per Mb) and is
        stored as a new ``sample_metadata["TMB"]`` column on the returned copy.

        Parameters
        ----------
        default_capture_size : float, default 40
            Capture size in Mb applied to every sample unless overridden via
            ``capture_size_dict``.
        group_col : str, default "subtype"
            ``sample_metadata`` column used to look up per-group capture sizes
            in ``capture_size_dict``.
        capture_size_dict : dict, optional
            Mapping ``{group_value: capture_size_mb}``; samples whose
            ``group_col`` value matches a key use that capture size instead of
            ``default_capture_size``. Use :func:`capture_size` to derive a size
            from a BED file.

        Returns
        -------
        PivotTable
            A copy with ``sample_metadata`` columns ``capture_size`` and ``TMB``.

        Raises
        ------
        KeyError
            If ``sample_metadata["mutations_count"]`` is absent. This column is
            populated by :meth:`MAF.to_mutation_table`; for tables built another
            way, set it manually before calling.
        """
        warnings.warn(
            "PivotTable.calculate_tmb() is a legacy normalized count and cannot "
            "audit event filters or callable territory. Use "
            "MAF.calculate_tmb_audit() for scientific TMB.",
            FutureWarning,
            stacklevel=2,
        )
        if "mutations_count" not in self.sample_metadata.columns:
            raise KeyError(
                "calculate_tmb requires sample_metadata['mutations_count'], which "
                "is populated by MAF.to_mutation_table(). For tables built another "
                "way, set table.sample_metadata['mutations_count'] manually first."
            )
        table = self.copy()
        table.sample_metadata["capture_size"] = default_capture_size

        if capture_size_dict is not None:
            for group, size in capture_size_dict.items():
                mask = table.sample_metadata[group_col] == group
                table.sample_metadata.loc[mask, "capture_size"] = size

        table.sample_metadata["TMB"] = (
            table.sample_metadata["mutations_count"]
            / table.sample_metadata["capture_size"]
        )
        return table

    def calculate_feature_frequency(
        self,
        observation_mask: "ObservationMask | None" = None,
    ) -> pd.Series[float]:
        """
        Calculate mutation frequency for each feature.

        Computes the frequency of each feature (gene/mutation/signature) across
        all samples by converting the data to binary format and calculating the
        proportion of samples with mutations for each feature.

        Treats any non-False value as indicating the presence of a mutation,
        effectively converting the data to binary (mutated/not mutated) before
        frequency calculation.

        Returns
        -------
        pd.Series
            Mutation frequency for each feature, indexed by feature names.
            Values range from 0.0 (no mutations in any sample) to 1.0
            (mutations in all samples).

        Notes
        -----
        This method is equivalent to calling:

        1. Convert PivotTable to binary format using `to_binary_table()`
        2. Sum mutations across samples (axis=1)
        3. Divide by total number of samples

        The frequency represents the proportion of samples that have a mutation
        for each feature, regardless of the specific mutation type or value.

        Examples
        --------
        >>> # Create example mutation data
        >>> data = pd.DataFrame({
        ...     'sample1': [True, False, True],
        ...     'sample2': [False, True, True],
        ...     'sample3': [True, True, False]
        ... }, index=['TP53', 'KRAS', 'EGFR'])
        >>> table = PivotTable(data)
        >>> frequencies = table.calculate_feature_frequency()
        >>> print(frequencies)
        TP53     0.666667
        KRAS     0.666667
        EGFR     0.666667
        dtype: float64

        >>> # Frequency shows proportion of samples with each mutation
        >>> print(f"TP53 is mutated in {frequencies['TP53']:.1%} of samples")
        TP53 is mutated in 66.7% of samples

        See Also
        --------
        to_binary_table : Convert PivotTable to binary mutation format
        add_freq : Add frequency columns to feature_metadata
        filter_by_freq : Filter features by frequency threshold
        """
        from . import pivot_frequency

        return pivot_frequency.calculate_feature_frequency(
            self, observation_mask=observation_mask
        )

    def add_freq(
        self,
        groups: Optional[Dict[str, "PivotTable"]] = None,
        group_col: Optional[str] = None,
        observation_mask: "ObservationMask | None" = None,
    ) -> "PivotTable":
        """
        Add mutation frequency columns to feature_metadata.

        Calculates overall mutation frequency and optionally group-specific
        frequencies for all features, adding these as new columns to the
        feature_metadata DataFrame. This enables frequency-based filtering
        and analysis operations.

        Parameters
        ----------
        groups : Dict[str, PivotTable], optional
            Dictionary mapping group names to PivotTable objects for calculating
            group-specific mutation frequencies. Each PivotTable should represent
            a subset of samples belonging to a specific group (e.g., cancer subtypes,
            treatment groups, etc.).

            Example: {"LUAD": luad_table, "LUSC": lusc_table, "Control": control_table}
        group_col : str, optional
            Convenience alternative to ``groups``: a ``sample_metadata`` column to
            split samples by. ``add_freq(group_col="subtype")`` is equivalent to
            building ``{value: self.subset(samples=...==value)}`` for each distinct
            value automatically. Mutually exclusive with ``groups``.

        Returns
        -------
        PivotTable
            A new PivotTable (copy) with frequency columns added to feature_metadata:

            - "{group_name}_freq" : float
                Frequency for each group specified in the groups dictionary
            - "freq" : float
                Overall frequency across all samples in the current PivotTable

        Raises
        ------
        TypeError
            If any value in the groups dictionary is not a PivotTable instance.

        Notes
        -----
        The frequency calculation treats any non-False value as indicating mutation
        presence. Frequencies are calculated as:

        frequency = (number of mutated samples) / (total number of samples)

        Group-specific frequencies are calculated independently for each group's
        PivotTable, while the overall frequency uses all samples in the current
        PivotTable.

        Examples
        --------
        >>> # Add overall frequency only
        >>> table_with_freq = pivot_table.add_freq()
        >>> print(table_with_freq.feature_metadata.columns)
        Index(['freq'], dtype='object')

        >>> # Add group-specific frequencies
        >>> luad_subset = pivot_table.subset(samples=luad_sample_mask)
        >>> lusc_subset = pivot_table.subset(samples=lusc_sample_mask)
        >>> groups = {"LUAD": luad_subset, "LUSC": lusc_subset}
        >>> table_with_freq = pivot_table.add_freq(groups=groups)
        >>> print(table_with_freq.feature_metadata.columns)
        Index(['LUAD_freq', 'LUSC_freq', 'freq'], dtype='object')

        >>> # Use frequencies for filtering
        >>> high_freq_features = table_with_freq.filter_by_freq(threshold=0.1)
        >>> luad_specific = table_with_freq[
        ...     (table_with_freq.feature_metadata['LUAD_freq'] > 0.2) &
        ...     (table_with_freq.feature_metadata['LUSC_freq'] < 0.05)
        ... ]

        See Also
        --------
        calculate_feature_frequency : Calculate frequency for current PivotTable
        filter_by_freq : Filter features by frequency threshold
        sort_features : Sort features by metadata columns including frequency
        """
        from . import pivot_frequency

        return pivot_frequency.add_freq(
            self,
            PivotTable,
            groups=groups,
            group_col=group_col,
            observation_mask=observation_mask,
        )

    def add_exon_size(
        self,
        col: str = "exon_size",
        metric: str = "transcript_length",
        force_download: bool = False,
    ) -> "PivotTable":
        """Add per-feature exon size (canonical-transcript length, bp) to metadata.

        Looks each feature (gene symbol) up against Ensembl BioMart via
        :func:`pymaftools.utils.geneinfo.get_exon_size` (cached to
        ``data/ensembl_gene_sizes.tsv`` on first use). Useful for grouping genes
        by size, e.g. separating large mutation-prone genes (TTN, MUC16) from
        compact drivers before an oncoplot::

            pt = pt.add_exon_size()
            pt.feature_metadata["size_group"] = pd.cut(
                pt.feature_metadata["exon_size"], bins=[0, 5000, 15000, 1e9],
                labels=["Small", "Medium", "Large"],
            )
            pt.plot.oncoplot().main().group_features(by="size_group").render()

        Parameters
        ----------
        col : str, default "exon_size"
            feature_metadata column to write the size into.
        metric : str, default "transcript_length"
            Size metric; see :func:`get_exon_size`.
        force_download : bool, default False
            Force a fresh BioMart download instead of using the cache.

        Returns
        -------
        PivotTable
            A copy with ``feature_metadata[col]`` populated (NaN for genes not
            found in Ensembl).
        """
        from ..utils.geneinfo import get_exon_size

        table = self.copy()
        sizes = get_exon_size(table.index, metric=metric, force_download=force_download)
        table.feature_metadata[col] = sizes.reindex(table.index).values
        return table

    def add_mutation_density(
        self,
        col: str = "mutation_density_per_kb",
        size_col: str | None = None,
        metric: str = "cds_length",
        observation_mask=None,
        force_download: bool = False,
    ) -> "PivotTable":
        """Add length-normalized mutation density (mutated-sample frequency per kb).

        Normalizes each feature's mutated-sample frequency by its coding or
        exon length in kilobases (``freq / (size_bp / 1000)``), helping
        separate compact drivers (e.g. ``TP53``, ``KRAS``) from long
        passenger genes (e.g. ``TTN``, ``MUC16``).

        Parameters
        ----------
        col : str, default "mutation_density_per_kb"
            ``feature_metadata`` column to write the density values into.
        size_col : str or None, default None
            ``feature_metadata`` column holding gene length in bp. Defaults to
            ``metric`` (e.g. ``"cds_length"`` or ``"transcript_length"``) so
            calling :meth:`add_exon_size` with ``"transcript_length"`` never
            silently overrides a ``metric="cds_length"`` density calculation.
            Populated via :meth:`add_exon_size` if not already present.
        metric : str, default "cds_length"
            Size metric passed to :meth:`add_exon_size` when ``size_col`` is
            not already present (``"cds_length"`` or ``"transcript_length"``).
        observation_mask : ObservationMask or None, default None
            Optional observation mask overriding the table's attached mask.
        force_download : bool, default False
            Passed to :meth:`add_exon_size` when fetching gene sizes.

        Returns
        -------
        PivotTable
            A copy with ``feature_metadata[col]`` populated (``NaN`` for genes
            with missing or non-positive size) and provenance recorded in
            ``table.attrs["mutation_density"]``.
        """
        from . import pivot_frequency

        return pivot_frequency.add_mutation_density(
            self,
            col=col,
            size_col=size_col,
            metric=metric,
            observation_mask=observation_mask,
            force_download=force_download,
        )

    def add_flags_annotation(
        self,
        col: str = "is_flag_gene",
        flags_genes: Optional[List[str]] = None,
    ) -> "PivotTable":
        """Annotate whether each feature is in the FLAGS gene list.

        Uses the bundled Shyr et al. (2014) FLAGS (frequently mutated genes in
        public exomes) list by default, or a custom ``flags_genes`` iterable.

        Parameters
        ----------
        col : str, default "is_flag_gene"
            Boolean ``feature_metadata`` column to write.
        flags_genes : list of str or None, default None
            Optional custom list of gene symbols. Defaults to the bundled
            Shyr et al. (2014) FLAGS list.

        Returns
        -------
        PivotTable
            A copy with boolean ``feature_metadata[col]`` populated.
        """
        from . import pivot_frequency

        return pivot_frequency.add_flags_annotation(
            self,
            col=col,
            flags_genes=flags_genes,
        )

    def sort_features(
        self,
        by: str | List[str] = "freq",
        ascending: bool | List[bool] = False,
    ) -> "PivotTable":
        """
        Sort features (rows) by one or more columns in feature_metadata.

        Parameters
        ----------
        by : str or list of str, default "freq"
            feature_metadata column(s) to sort by. A list sorts hierarchically,
            e.g. ``by=["size_group", "freq"]`` keeps each group contiguous and
            orders within it by freq.
        ascending : bool or list of bool, default False
            Sort order(s). False for descending (highest values first). When
            ``by`` is a list, may be a matching list of booleans.

        Returns
        -------
        PivotTable
            New PivotTable with features sorted by the specified column(s).

        Raises
        ------
        ValueError
            If any specified column is not found in feature_metadata.
        """
        from . import pivot_sorting

        return pivot_sorting.sort_features(self, by=by, ascending=ascending)

    def sort_samples_by_mutations(self, top: int = 10) -> "PivotTable":
        """
        Sort samples by their mutation patterns.

        Uses a binary encoding approach where mutation patterns of the top
        mutated features are converted to integers for sorting.

        Parameters
        ----------
        top : int, default 10
            Number of top features to consider for sorting.

        Returns
        -------
        PivotTable
            New PivotTable with samples sorted by mutation patterns.
            The mutation weight is added to sample_metadata.
        """

        from . import pivot_sorting

        return pivot_sorting.sort_samples_by_mutations(self, top=top)

    def sort_samples_by_group(
        self, group_col: str, group_order: List[str], top: int = 10
    ) -> "PivotTable":
        """
        Sort samples by group membership and then by mutation patterns.

        First sorts samples according to the specified group order, then within
        each group, applies mutation-based sorting using `sort_samples_by_mutations`.
        This creates a hierarchical sorting where group membership is the primary
        sort key and mutation patterns are the secondary key.

        Parameters
        ----------
        group_col : str
            The column name in sample_metadata containing group information
            (e.g., "subtype", "treatment", "stage").
        group_order : List[str]
            The desired order of groups for sample arrangement.
            Groups will be ordered as specified in this list.
        top : int, default 10
            The number of top features (highest frequency) to consider
            when sorting samples by mutation patterns within each group.

        Returns
        -------
        PivotTable
            A new PivotTable with samples sorted first by group membership,
            then by mutation patterns within each group.

        Raises
        ------
        ValueError
            If the specified group_col is not found in sample_metadata.

        Notes
        -----
        This method is useful for creating organized visualizations where you want
        to group samples by a specific criterion (e.g., cancer subtype) while
        maintaining mutation-based ordering within each group.

        The mutation-based sorting within groups uses the `sort_samples_by_mutations`
        method, which converts mutation patterns to binary encodings for sorting.

        Examples
        --------
        >>> # Sort samples by cancer subtype, then by mutation patterns
        >>> sorted_table = pivot_table.sort_samples_by_group(
        ...     group_col="subtype",
        ...     group_order=["LUAD", "LUSC", "SCLC"],
        ...     top=15
        ... )

        >>> # Sort by treatment response, considering top 20 mutations
        >>> sorted_table = pivot_table.sort_samples_by_group(
        ...     group_col="response",
        ...     group_order=["Complete", "Partial", "Stable", "Progressive"],
        ...     top=20
        ... )

        See Also
        --------
        sort_samples_by_mutations : Sort samples by mutation patterns only
        sort_features : Sort features by metadata columns
        subset : Select specific samples or features
        """
        from . import pivot_sorting

        return pivot_sorting.sort_samples_by_group(
            self, group_col=group_col, group_order=group_order, top=top
        )

    def pca(self, to_binary: bool = False) -> Tuple[pd.DataFrame, np.ndarray, PCA]:
        """
        Perform Principal Component Analysis on the PivotTable.

        Parameters
        ----------
        to_binary : bool, default False
            Whether to convert the data to binary format before PCA.

        Returns
        -------
        tuple
            - pca_result_df : pd.DataFrame with PC1 and PC2 for each sample
            - explained_variance : np.ndarray of variance ratios for PC1 and PC2
            - pca : sklearn.decomposition.PCA fitted object
        """
        pivot_table = self.to_binary_table() if to_binary else self
        pca = PCA(n_components=2)
        try:
            pca_result = pca.fit_transform(
                pivot_table.T
            )  # Transpose since samples should be rows
        except (TypeError, ValueError) as exc:
            if not to_binary and any(
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
                for dtype in pivot_table.dtypes
            ):
                raise ValueError(
                    f"{type(self).__name__} contains non-numeric (e.g. mutation "
                    "classification string) values and cannot run PCA directly. "
                    "Pass `to_binary=True` (e.g. `table.pca(to_binary=True)` or "
                    "`table.plot.pca(to_binary=True)`)."
                ) from exc
            raise
        explained_variance = pca.explained_variance_ratio_
        pca_result_df = pd.DataFrame(
            pca_result, index=pivot_table.columns, columns=["PC1", "PC2"]
        )
        return pca_result_df, explained_variance, pca

    PCA = deprecated_alias(pca, "PivotTable.PCA()", "PivotTable.pca()")

    def head(self, n: int = 50) -> "PivotTable":
        """
        Return the first n features (rows) subset of the PivotTable.

        Parameters
        ----------
        n : int, default 50
            Number of features to return.

        Returns
        -------
        PivotTable
            PivotTable subset containing only the first n features.
        """
        pivot_table = self.copy()
        head_indices = pivot_table.index[:n].tolist()
        return pivot_table.subset(features=head_indices)

    def tail(self, n: int = 50) -> "PivotTable":
        """
        Return the last n features (rows) subset of the PivotTable.

        Parameters
        ----------
        n : int, default 50
            Number of features to return.

        Returns
        -------
        PivotTable
            PivotTable subset containing only the last n features.
        """
        pivot_table = self.copy()
        tail_indices = pivot_table.index[-n:].tolist()
        return pivot_table.subset(features=tail_indices)

    def filter_by_freq(self, threshold: float = 0.05) -> "PivotTable":
        """
        Filter features by their mutation frequency.

        Parameters
        ----------
        threshold : float, default 0.05
            Minimum frequency threshold (0 to 1).

        Returns
        -------
        PivotTable
            PivotTable containing only features with freq >= threshold.

        Raises
        ------
        ValueError
            If 'freq' column is not found in feature_metadata.
        """
        from . import pivot_filtering

        return pivot_filtering.filter_by_freq(self, threshold=threshold)

    def filter_by_variance(
        self,
        threshold: float = None,
        method: Literal["var", "mad"] = "var",
        quantile: float = None,
    ) -> "PivotTable":
        """
        Filter features by variance or median absolute deviation.

        Parameters
        ----------
        threshold : float, optional
            Minimum variance/MAD threshold. Features with scores >= threshold
            are kept. If None, ``quantile`` must be specified.
        method : {"var", "mad"}, default "var"
            Dispersion metric:
            - "var": variance
            - "mad": median absolute deviation
        quantile : float, optional
            Quantile cutoff (0–1). E.g. ``quantile=0.75`` keeps the top 25%
            most variable features. Overrides ``threshold`` when both given.

        Returns
        -------
        PivotTable
            Filtered PivotTable with dispersion scores in ``feature_metadata``.

        Raises
        ------
        ValueError
            If neither ``threshold`` nor ``quantile`` is specified, or if
            ``method`` is not supported.
        """
        from . import pivot_filtering

        return pivot_filtering.filter_by_variance(
            self, threshold=threshold, method=method, quantile=quantile
        )

    def filter_by_statistical_test(
        self,
        group_col: str,
        method: Literal["ttest", "mann_whitney", "kruskal", "anova"] = "kruskal",
        alpha: float = 0.05,
    ) -> "PivotTable":
        """
        Filter features by a statistical test across sample groups.

        For each feature, performs the chosen test on groups defined by
        ``group_col`` in ``sample_metadata``, applies FDR correction, and
        returns only features with adjusted p-value < ``alpha``.

        Parameters
        ----------
        group_col : str
            Column in ``sample_metadata`` defining sample groups.
        method : {"ttest", "mann_whitney", "kruskal", "anova"}, default "kruskal"
            Statistical test. ``ttest`` and ``mann_whitney`` require exactly
            two groups; ``kruskal`` and ``anova`` support two or more.
        alpha : float, default 0.05
            Significance threshold applied after FDR correction.

        Returns
        -------
        PivotTable
            Filtered PivotTable with ``p_value`` and ``adjusted_p_value``
            columns added to ``feature_metadata``.

        Raises
        ------
        ValueError
            If ``method`` is unsupported or group count doesn't match the test.
        """
        from . import pivot_filtering

        return pivot_filtering.filter_by_statistical_test(
            self, group_col=group_col, method=method, alpha=alpha
        )

    def to_cooccur_matrix(self, freq: bool = True) -> "CooccurrenceMatrix":
        """
        Convert to co-occurrence matrix format.

        Parameters
        ----------
        freq : bool, default True
            If True, divide each count by the number of samples that could
            show the co-occurrence. Without an
            :class:`~pymaftools.core.ObservationMask` that is every sample.
            With one, it is the number of samples observed for *both* features;
            a pair with no jointly observed sample is NaN.
            If False, return raw co-occurrence counts.

        Returns
        -------
        CooccurrenceMatrix
            Matrix showing feature co-occurrence patterns. For frequencies of a
            masked table, ``jointly_observed`` holds the per-pair denominators.

        Raises
        ------
        ValueError
            If ``freq=True`` and the attached mask is misaligned with the table
            or marks a present event as unobserved.
        """
        from .PairwiseMatrix import CooccurrenceMatrix

        table = self.to_binary_table()
        matrix = table.astype(int)
        cooccur_matrix = matrix.dot(matrix.T)
        if not freq:
            return CooccurrenceMatrix(cooccur_matrix)
        if self.observation_mask is None:
            return CooccurrenceMatrix(cooccur_matrix / matrix.shape[1])

        # Validates alignment and rejects present events marked unobserved.
        self.observation_mask.calculate_feature_frequency(table)
        observed = self.observation_mask.to_frame().astype(int)
        jointly_observed = observed.dot(observed.T)
        frequency = CooccurrenceMatrix(
            cooccur_matrix / jointly_observed.where(jointly_observed > 0)
        )
        frequency.jointly_observed = jointly_observed
        return frequency

    def to_binary_table(
        self,
        threshold: float | None = None,
        comparison: Literal["gt", "ge", "lt", "le", "abs_gt"] = "gt",
    ) -> "PivotTable":
        """
        Convert PivotTable to binary format.

        Boolean, 0/1, and categorical event tables are converted directly.
        Continuous numeric tables require an explicit threshold so that values
        are not silently interpreted as event presence. Missing values are
        always treated as absence.

        Parameters
        ----------
        threshold : float, optional
            Numeric cutoff used for continuous data. Required when the table
            contains numeric values other than 0 and 1.
        comparison : {"gt", "ge", "lt", "le", "abs_gt"}, default "gt"
            Comparison to apply against ``threshold``.

        Returns
        -------
        PivotTable
            Bool PivotTable where True indicates mutation presence.

        Raises
        ------
        ValueError
            If continuous numeric data is present without a threshold, the
            comparison is invalid, or thresholding is requested for
            non-numeric data.
        """
        comparisons = {
            "gt": lambda data: data > threshold,
            "ge": lambda data: data >= threshold,
            "lt": lambda data: data < threshold,
            "le": lambda data: data <= threshold,
            "abs_gt": lambda data: data.abs() > threshold,
        }
        if comparison not in comparisons:
            raise ValueError(
                f"Unknown comparison '{comparison}'. Expected one of "
                f"{sorted(comparisons)}."
            )

        if threshold is None:
            numeric_columns = [
                column
                for column, dtype in self.dtypes.items()
                if pd.api.types.is_numeric_dtype(dtype)
                and not pd.api.types.is_bool_dtype(dtype)
            ]
            numeric_values = pd.unique(
                pd.DataFrame(self.loc[:, numeric_columns]).to_numpy().ravel()
            )
            numeric_values = numeric_values[pd.notna(numeric_values)]
            if len(numeric_values) and not set(numeric_values).issubset({0, 1}):
                raise ValueError(
                    "Continuous numeric data requires an explicit threshold, "
                    "for example to_binary_table(threshold=1.0)."
                )
            binary_data = self.notna() & self.ne(False) & self.ne(0)
        else:
            try:
                numeric_data = self.apply(pd.to_numeric, errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Threshold conversion requires a fully numeric PivotTable."
                ) from exc
            binary_data = numeric_data.notna() & comparisons[comparison](numeric_data)

        return self._from_dataframe(
            binary_data.astype(bool),
            self.feature_metadata,
            self.sample_metadata,
            observation_mask=self.observation_mask,
            sample_manifest=self.sample_manifest,
        )

    def mutation_enrichment_test(
        self,
        group_col: str,
        group1: str,
        group2: str,
        alpha: float = 0.05,
        minimum_mutations: int = 2,
        method: Literal["chi2", "fisher"] = "fisher",
        analysis_unit: Literal["sample", "patient"] = "sample",
        confidence_level: float = 0.95,
    ) -> pd.DataFrame:
        """
        Perform statistical enrichment test for mutations between two groups.

        Tests whether specific mutations are significantly enriched in one group
        compared to another using either Chi-squared test or Fisher's exact test.
        Multiple testing correction is applied using the Benjamini-Hochberg method.

        ``odds_ratio`` is the odds of being mutated in ``group1`` divided by the
        odds in ``group2``: above 1 (``log2_odds_ratio`` above 0) the feature is
        enriched in ``group1``, below 1 in ``group2``.

        Parameters
        ----------
        group_col : str
            Column name in sample_metadata that contains group assignments.
        group1 : str
            Name of the first group to compare.
        group2 : str
            Name of the second group to compare.
        alpha : float, default 0.05
            Significance level for multiple testing correction.
        minimum_mutations : int, default 2
            Minimum total number of mutated observations across both groups
            required to include a feature in the tested family.
        method : {"chi2", "fisher"}, default "fisher"
            Statistical test method to use:
            - "chi2": Chi-squared test of independence
            - "fisher": Fisher's exact test
        analysis_unit : {"sample", "patient"}, default "sample"
            Unit assumed independent. Patient-level analysis requires an
            attached ``SampleManifest`` and rejects repeated eligible patients.
        confidence_level : float, default 0.95
            Confidence level for the continuity-corrected odds-ratio interval.

        Returns
        -------
        pd.DataFrame
            Results DataFrame with the following columns:
            - "{group1}_True": Count of mutated samples in group1
            - "{group1}_False": Count of non-mutated samples in group1
            - "{group2}_True": Count of mutated samples in group2
            - "{group2}_False": Count of non-mutated samples in group2
            - group-specific observed denominators
            - continuity-corrected odds ratio and confidence interval
            - "tested": whether the feature entered the declared test family
            - "p_value": Raw p-values from statistical test
            - "adjusted_p_value": FDR-corrected p-values
            - "is_significant": Boolean indicating significance after correction
            - "test_method": Method used for testing

        Raises
        ------
        ValueError
            If unsupported statistical method is specified.

        Notes
        -----
        The method creates 2x2 contingency tables for each feature::

                         Group1   Group2
            Mutated         a        b
            Not mutated     c        d

        Features with fewer than `minimum_mutations` mutated observations in
        total across both groups are excluded from the tested family.

        Examples
        --------
        >>> # Test for mutations enriched in LUAD vs LUSC
        >>> results = pivot_table.mutation_enrichment_test(
        ...     group_col="subtype",
        ...     group1="LUAD",
        ...     group2="LUSC",
        ...     method="fisher"
        ... )
        >>> significant = results[results["is_significant"]]
        >>> print(f"Found {len(significant)} significantly enriched mutations")

        See Also
        --------
        scipy.stats.chi2_contingency : Chi-squared test implementation
        scipy.stats.fisher_exact : Fisher's exact test implementation
        statsmodels.stats.multitest.multipletests : Multiple testing correction
        """

        from . import pivot_stats

        return pivot_stats.mutation_enrichment_test(
            self,
            group_col=group_col,
            group1=group1,
            group2=group2,
            alpha=alpha,
            minimum_mutations=minimum_mutations,
            method=method,
            analysis_unit=analysis_unit,
            confidence_level=confidence_level,
        )

    def somatic_interactions(
        self,
        top: int = 25,
        alpha: float = 0.05,
        *,
        burden_strata: Optional[int] = None,
        strata_col: Optional[str] = None,
        analysis_unit: Literal["sample", "patient"] = "sample",
    ) -> pd.DataFrame:
        """Pairwise Fisher tests for gene co-occurrence and mutual exclusivity.

        Tests every unique unordered pair among the ``top`` most frequently
        mutated features and applies Benjamini-Hochberg FDR across testable
        pairs. When an :class:`~pymaftools.core.ObservationMask` is attached,
        each pair uses only jointly observed samples.

        Parameters
        ----------
        top : int, default 25
            Number of most frequently mutated features to include.
        alpha : float, default 0.05
            BH-FDR significance threshold for ``is_significant``.
        burden_strata : int or None, default None
            Stratify by this many quantile bins of per-sample mutation burden
            (mutated features per sample across the whole table) and use a
            Mantel-Haenszel test instead of Fisher's exact test. Removes
            co-occurrence driven only by hypermutated samples. Samples with
            equal burden share a bin; if ties leave fewer bins than requested, a
            warning is issued and the provenance records both numbers.
        strata_col : str or None, default None
            ``sample_metadata`` column (e.g. subtype) to stratify by, alone or
            combined with ``burden_strata``.
        analysis_unit : {"sample", "patient"}, default "sample"
            Unit assumed independent. ``"sample"`` warns when several samples
            belong to one patient. ``"patient"`` merges each patient's samples
            before testing: a feature is mutated (or observed) in a patient if
            it is in any of the samples, and every count is a number of
            patients. A patient's burden is the highest ``mutations_count`` of
            its samples (without that column, the mutated features after
            merging), and ``strata_col`` must have one value per patient.
            Patient IDs come from the attached
            :class:`~pymaftools.core.SampleManifest`, otherwise from
            ``sample_metadata["patient_id"]``.

        Returns
        -------
        pd.DataFrame
            One row per unordered feature pair with ``gene1``, ``gene2``,
            ``odds_ratio``, ``p_value``, 2x2 counts, ``adjusted_p_value``,
            ``interaction``, ``is_significant``, ``test_method`` and
            ``n_strata``.

        Examples
        --------
        >>> stats = table.somatic_interactions(top=20, burden_strata=4)  # doctest: +SKIP
        >>> stats = table.somatic_interactions(analysis_unit="patient")  # doctest: +SKIP
        """
        from ..plot.wes import somatic_interactions

        return somatic_interactions(
            self,
            top=top,
            alpha=alpha,
            burden_strata=burden_strata,
            strata_col=strata_col,
            analysis_unit=analysis_unit,
            _warning_stacklevel=3,
        )

    def compute_similarity(
        self,
        method: Literal[
            "cosine", "hamming", "jaccard", "pearson", "spearman", "kendall"
        ] = "cosine",
    ) -> "SimilarityMatrix":
        """
        Compute sample similarity matrix using specified metric.

        Parameters
        ----------
        method : {"cosine", "hamming", "jaccard", "pearson", "spearman", "kendall"}, default "cosine"
            Similarity metric to use.

        Returns
        -------
        SimilarityMatrix
            Pairwise similarity matrix between samples.

        Raises
        ------
        ValueError
            If unsupported similarity method is specified.
        """
        # Get the data as a numpy array if it's not already in that format
        X = self.T.values if hasattr(self.T, "values") else np.array(self.T)
        try:
            if method == "cosine":
                # Calculate cosine similarity
                similarity = cosine_similarity(X)

            elif method in {"hamming", "jaccard"}:
                # Calculate Hamming or Jaccard similarity (1 - distance)
                similarity = 1 - pairwise_distances(X, metric=method)
            elif method in {"pearson", "spearman", "kendall"}:
                X_df = pd.DataFrame(X.T)
                similarity = X_df.corr(method=method).values
            else:
                raise ValueError(f"Unsupported similarity method: {method}")
        except ValueError:
            raise ValueError(
                f"Error calculating similarity with method '{method}'. "
                "Ensure the data is numeric and properly formatted."
            )

        similarity_df = pd.DataFrame(
            similarity, index=self.columns, columns=self.columns
        )
        from .PairwiseMatrix import SimilarityMatrix

        return SimilarityMatrix(similarity_df)

    def order(self, group_col: str, group_order: List[str]) -> "PivotTable":
        """
        Reorder samples by group membership.

        Parameters
        ----------
        group_col : str
            Column name in sample_metadata containing group information.
        group_order : List[str]
            Order of groups for sample arrangement.

        Returns
        -------
        PivotTable
            PivotTable with samples ordered by group membership.

        Raises
        ------
        ValueError
            If the metadata column is missing or ``group_order`` contains
            duplicate values.
        """
        if group_col not in self.sample_metadata.columns:
            raise ValueError(f"Column '{group_col}' not found in sample_metadata.")
        if len(group_order) != len(set(group_order)):
            raise ValueError("group_order must not contain duplicate values.")

        ordered_samples = []
        for group in group_order:
            ordered_samples.extend(
                self.sample_metadata.index[
                    self.sample_metadata[group_col] == group
                ].tolist()
            )

        remaining = self.columns[~self.columns.isin(ordered_samples)].tolist()
        return self.subset(samples=ordered_samples + remaining)

    @staticmethod
    def prepare_data(maf: "MAF") -> "PivotTable":
        """
        Prepare and process MAF data into a sorted PivotTable.

        Filters MAF for nonsynonymous mutations, converts to PivotTable,
        adds frequency calculations, and sorts by feature frequency
        and sample mutation patterns.

        Parameters
        ----------
        maf : MAF
            Input MAF object containing mutation data.

        Returns
        -------
        PivotTable
            Processed and sorted PivotTable ready for analysis.
        """
        from .MAF import MAF

        filtered_all_case_maf = maf.filter_maf(MAF.nonsynonymous_types)
        pivot_table = filtered_all_case_maf.to_pivot_table()
        sorted_pivot_table = (
            pivot_table.add_freq().sort_features().sort_samples_by_mutations()
        )
        return sorted_pivot_table

    def add_sample_metadata(
        self,
        sample_metadata: pd.DataFrame | pd.Series,
        fill_value: Optional[Union[str, float]] = None,
        force: bool = False,
    ) -> "PivotTable":
        """
        Return a new table with sample metadata added (not in place).

        Assign the result: ``table = table.add_sample_metadata(clinical)``.
        Rows are matched by sample ID, so the table may be sorted or subset
        before or after this call.

        This method ensures that:
        1. Only samples existing in the PivotTable are added
        2. Existing columns are not overwritten unless forced
        3. Type consistency is maintained

        Parameters
        ----------
        sample_metadata : pd.DataFrame or pd.Series
            New metadata to add, indexed by sample names (the table's
            ``columns``). A named ``Series`` is treated as one column.
        fill_value : Optional[Union[str, float]], default None
            Value used for samples absent from ``sample_metadata``. ``None``
            leaves them as missing (NaN).
        force : bool, default False
            If True, allow overwriting existing columns.

        Returns
        -------
        PivotTable
            PivotTable with updated sample metadata.

        Raises
        ------
        ValueError
            If sample names don't match or columns conflict without force=True.

        Examples
        --------
        >>> # Add new metadata columns
        >>> new_meta = pd.DataFrame({
        ...     'age': [65, 72, 58],
        ...     'stage': ['I', 'II', 'III']
        ... }, index=['sample1', 'sample2', 'sample3'])
        >>> table_with_meta = table.add_sample_metadata(new_meta)
        """
        pivot_table = self.copy()
        sample_metadata = _coerce_metadata_frame(sample_metadata, "sample_metadata")

        # ID mismatches between a MAF and clinical tables are usually a
        # barcode-level mismatch (aliquot vs sample vs patient); make them loud.
        _check_sample_id_overlap(self.columns, sample_metadata.index)
        missing_samples = sample_metadata.index.difference(self.columns)
        if not missing_samples.empty:
            sample_metadata = sample_metadata.loc[
                sample_metadata.index.isin(self.columns)
            ]

        # Check for column conflicts
        existing_cols = set(pivot_table.sample_metadata.columns)
        new_cols = set(sample_metadata.columns)
        conflicts = existing_cols & new_cols

        if conflicts and not force:
            raise ValueError(
                f"Column conflicts detected: {list(conflicts)}. "
                "Use force=True to overwrite existing columns."
            )

        # If forcing, remove conflicting columns from existing metadata
        if conflicts and force:
            print(f"Overwriting existing columns: {list(conflicts)}")
            pivot_table.sample_metadata = pivot_table.sample_metadata.drop(
                columns=conflicts
            )

        # Add new metadata, only for non-conflicting columns if not forcing
        if not force:
            sample_metadata = sample_metadata[
                [col for col in sample_metadata.columns if col not in existing_cols]
            ]

        # Combine metadata. ``combine_first`` returns the *sorted* union of
        # both indexes, so realign to the table's sample order (values are
        # matched by sample ID; only the row order is restored).
        pivot_table.sample_metadata = pivot_table.sample_metadata.combine_first(
            sample_metadata
        ).reindex(pivot_table.columns)
        if fill_value is not None:
            pivot_table.sample_metadata = pivot_table.sample_metadata.fillna(fill_value)

        pivot_table._validate_metadata()
        return pivot_table

    def add_feature_metadata(
        self,
        feature_metadata: pd.DataFrame | pd.Series,
        fill_value: Optional[Union[str, float]] = None,
        force: bool = False,
    ) -> "PivotTable":
        """
        Return a new table with feature metadata added (not in place).

        Assign the result: ``table = table.add_feature_metadata(annotation)``.
        Rows are matched by feature ID, whatever the table's row order.

        This method ensures that:
        1. Only features existing in the PivotTable are added
        2. Existing columns are not overwritten unless forced
        3. Type consistency is maintained

        Parameters
        ----------
        feature_metadata : pd.DataFrame or pd.Series
            New metadata to add, indexed by feature names (the table's
            ``index``). A named ``Series`` is treated as one column.
        fill_value : Optional[Union[str, float]], default None
            Value used for features absent from ``feature_metadata``. ``None``
            leaves them as missing (NaN).
        force : bool, default False
            If True, allow overwriting existing columns.

        Returns
        -------
        PivotTable
            PivotTable with updated feature metadata.

        Raises
        ------
        ValueError
            If feature names don't match or columns conflict without force=True.

        Examples
        --------
        >>> # Add gene annotation metadata
        >>> gene_anno = pd.DataFrame({
        ...     'chromosome': ['17', '12', '3'],
        ...     'gene_type': ['tumor_suppressor', 'oncogene', 'oncogene']
        ... }, index=['TP53', 'KRAS', 'PIK3CA'])
        >>> table_with_anno = table.add_feature_metadata(gene_anno)
        """
        pivot_table = self.copy()
        feature_metadata = _coerce_metadata_frame(feature_metadata, "feature_metadata")

        # Check for features not in the PivotTable
        missing_features = set(feature_metadata.index) - set(self.index)
        if len(missing_features) == len(feature_metadata.index) and len(
            missing_features
        ):
            raise ValueError(
                f"None of the {len(feature_metadata.index)} feature_metadata index "
                f"values match this table's features (index). "
                f"Metadata index examples: {list(feature_metadata.index[:3])}; "
                f"table features examples: {list(self.index[:3])}. "
                "Re-index the metadata by the table's feature IDs first."
            )
        if missing_features:
            warnings.warn(
                f"{len(missing_features)} features in feature_metadata are not in the "
                f"table and will be ignored: {sorted(map(str, missing_features))[:5]}"
                f"{'...' if len(missing_features) > 5 else ''}",
                UserWarning,
                stacklevel=2,
            )
            feature_metadata = feature_metadata.loc[
                feature_metadata.index.isin(self.index)
            ]

        # Check for column conflicts
        existing_cols = set(pivot_table.feature_metadata.columns)
        new_cols = set(feature_metadata.columns)
        conflicts = existing_cols & new_cols

        if conflicts and not force:
            raise ValueError(
                f"Column conflicts detected: {list(conflicts)}. "
                "Use force=True to overwrite existing columns."
            )

        # If forcing, remove conflicting columns from existing metadata
        if conflicts and force:
            print(f"Overwriting existing columns: {list(conflicts)}")
            pivot_table.feature_metadata = pivot_table.feature_metadata.drop(
                columns=conflicts
            )

        # Add new metadata, only for non-conflicting columns if not forcing
        if not force:
            feature_metadata = feature_metadata[
                [col for col in feature_metadata.columns if col not in existing_cols]
            ]

        # Combine metadata; ``combine_first`` sorts the index, so restore the
        # table's feature order (values stay matched by feature ID).
        pivot_table.feature_metadata = pivot_table.feature_metadata.combine_first(
            feature_metadata
        ).reindex(pivot_table.index)
        if fill_value is not None:
            pivot_table.feature_metadata = pivot_table.feature_metadata.fillna(
                fill_value
            )

        pivot_table._validate_metadata()
        return pivot_table


# Register the base class itself so lookups for "PivotTable" succeed.
# __init_subclass__ only fires for subclasses, not for PivotTable itself.
PivotTable._subclass_registry[PivotTable.__name__] = PivotTable


def capture_size(bed_path: str) -> float:
    """
    Calculate the total capture size (in megabases) from a BED file.

    The BED file must have at least three columns: chrom, start, end.

    Parameters:
        bed_path (str): Path to the BED file.

    Returns:
        float: Total capture region size in megabases (Mb).
    """
    bed = pd.read_csv(bed_path, sep="\t", header=None)
    bed = bed.iloc[:, 0:3]
    bed.columns = ["chrom", "start", "end"]
    capture_length = bed.end - bed.start
    return capture_length.sum() / 1e6  # in MB


def _check_sample_id_overlap(table_samples: Any, metadata_samples: Any) -> None:
    """Raise when no IDs match; warn (with examples) when only some do."""
    table_ids = pd.Index(table_samples)
    metadata_ids = pd.Index(metadata_samples)
    matched = table_ids.intersection(metadata_ids)
    if len(table_ids) and len(metadata_ids) and matched.empty:
        raise ValueError(
            f"None of the {len(metadata_ids)} sample IDs in the metadata match the table "
            f"(table e.g. {table_ids[:3].tolist()}, metadata e.g. "
            f"{metadata_ids[:3].tolist()}). Check that both use the same "
            "barcode level, e.g. TCGA aliquot vs sample vs patient, and "
            "re-index the metadata by the table's sample IDs."
        )
    only_metadata = metadata_ids.difference(table_ids)
    only_table = table_ids.difference(metadata_ids)
    if not only_metadata.empty or not only_table.empty:
        warnings.warn(
            f"Sample ID mismatch: {len(matched)} matched, "
            f"{len(only_metadata)} only in metadata (ignored, e.g. "
            f"{only_metadata[:3].tolist()}), {len(only_table)} only in the "
            f"table (left missing, e.g. {only_table[:3].tolist()}).",
            UserWarning,
            stacklevel=3,
        )
