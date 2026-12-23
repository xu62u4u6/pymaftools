PivotTable
==========

``PivotTable`` is the core data structure in pymaftools: a feature × sample
matrix with two aligned metadata frames that travel with it through every
operation.

.. code-block:: text

   PivotTable
   ├── (the matrix)        features (rows) × samples (columns)
   ├── feature_metadata    one row per feature  (freq, pathway, exon_size, ...)
   └── sample_metadata     one row per sample   (subtype, TMB, sex, ...)

Subsetting, sorting and frequency calculations all keep the two metadata frames
in sync with the matrix, so you never have to re-align them by hand.

From a MAF
----------

A mutation ``PivotTable`` is produced from a :class:`~pymaftools.core.MAF.MAF`.
There are two granularities:

.. code-block:: python

   from pymaftools import load_example_maf

   maf = load_example_maf("multisample")

   table = maf.to_gene_table()       # gene × sample   (one row per gene)
   muts  = maf.to_mutation_table()   # mutation × sample (one row per variant)

``to_gene_table`` is what you want for an oncoplot. The returned object is a
``SmallVariationTable`` (a ``PivotTable`` subclass), so every method below
applies.

.. note::

   **Wild-type cells are the boolean ``False``; mutated cells hold the
   ``Variant_Classification`` string.** The matrix is therefore an ``object``
   dtype mixing ``False`` and strings like ``"Missense_Mutation"``. A
   ``PivotTable`` *is* a ``pandas.DataFrame`` (the matrix itself), so to get a
   plain mutated/not-mutated boolean mask, compare it directly against
   ``False``::

       mutated = table != False        # boolean feature × sample mask

   ``to_pivot_table`` is a backward-compatible alias for ``to_gene_table``;
   prefer ``to_gene_table`` in new code — the name states the granularity.

A typical prep chain turns the raw matrix into something ready to plot:

.. code-block:: python

   table = (
       maf.to_gene_table()
       .add_freq()                                  # feature_metadata["freq"]
       .sort_features(by="freq", ascending=False)   # high-freq genes on top
       .sort_samples_by_mutations()                 # waterfall the columns
   )

.. note::

   ``add_freq`` and ``sort_*`` return new tables, so keep them in one chain as
   above. For TMB, use ``MAF.calculate_tmb_audit`` with a ``SampleManifest`` and
   sample-specific callable territory; the legacy ``PivotTable.calculate_tmb``
   cannot audit numerator filters.

Inspecting the structure
-------------------------

.. code-block:: python

   table.shape                       # (n_features, n_samples)
   table.feature_metadata.head()     # per-gene annotations (freq, ...)
   table.sample_metadata.head()      # per-sample annotations (TMB, subtype, ...)
   table.sample_metadata["mutations_count"]   # added by to_gene_table

``mutations_count`` and the per-group ``tmb_*`` columns count each variant of a
sample once. A variant annotated to two overlapping genes marks both genes as
mutated in the table, adds one to the sample total, and is counted in the group
of its most damaging annotation. ``MAF.summary_stats()``, the overview, burden,
substitution, VAF and rainfall plots and ``MAF.detect_kataegis()`` count variants
the same way; gene-level results such as top genes keep every gene.

Persistence
-----------

HDF5 is the canonical persistence format. It preserves the matrix, concrete
``PivotTable`` subclass, feature metadata, and sample metadata.

.. code-block:: python

   from pymaftools import PivotTable, read_h5

   table.to_h5("mutation_table.h5")
   restored = PivotTable.read_h5("mutation_table.h5")
   restored = read_h5("mutation_table.h5")  # equivalent top-level helper

SQLite persistence is deprecated as of 0.5.0 because its practical limit of
roughly 2,000 columns is unsuitable for expression and other high-dimensional
omics matrices.

Subsetting
----------

``PivotTable.subset()`` filters by features (rows) and/or samples (columns),
with both metadata frames kept in sync automatically.

.. note::

   The examples in this and the next two sections are **illustrative**: the
   bundled ``multisample`` MAF carries only ``mutations_count`` in
   ``sample_metadata`` (no ``subtype``/``sex``/``age``), and its genes are not
   ``TP53``/``KRAS``/``EGFR`` (run ``table.feature_metadata.index[:10]`` to see
   the real ones). Substitute names/columns that exist in *your* data. For a
   runnable cohort that already has ``subtype`` (plus ``LUAD_freq``/``LUSC_freq``),
   load the bundled HDF5 fixture instead::

       from pymaftools import load_example_table
       table = load_example_table()

.. code-block:: python

   # By feature names (use names present in your table)
   subset = table.subset(features=["TP53", "KRAS", "EGFR"])

   # By boolean mask — samples of a specific subtype
   luad = table.subset(samples=table.sample_metadata["subtype"] == "LUAD")

   # Combine both — recurrent genes within one subtype
   result = table.subset(
       features=table.feature_metadata["freq"] > 0.1,
       samples=table.sample_metadata["subtype"] == "LUSC",
   )

.. tip::

   Masks are ordinary pandas boolean Series indexed by feature/sample name, so
   any pandas expression works (``.isin([...])``, ``&``, ``|``, ``~``). Because
   ``subset`` re-slices both metadata frames, the result is a self-consistent
   ``PivotTable`` you can hand straight to the next step.

Mutation frequency
------------------

``add_freq`` writes a ``freq`` column into ``feature_metadata`` (fraction of
samples mutated). Pass ``group_col=`` to additionally get one column per group:

.. code-block:: python

   # Overall freq only
   table = table.add_freq()

   # Per-subtype columns straight from a sample_metadata column:
   # adds LUAD_freq, LUSC_freq, ... alongside the overall freq
   table = table.add_freq(group_col="subtype")

   # Equivalent explicit form — pass the per-group subsets yourself
   table = table.add_freq(
       groups={
           "LUAD": table.subset(samples=table.sample_metadata.subtype == "LUAD"),
           "LUSC": table.subset(samples=table.sample_metadata.subtype == "LUSC"),
       }
   )

These per-group columns are what the grouped oncoplot draws as per-section
frequency strips (see :doc:`oncoplot`).

Sorting
-------

.. code-block:: python

   # Rows: by a feature_metadata column (single or multiple keys)
   table = table.sort_features(by="freq", ascending=False)
   table = table.sort_features(by=["size_group", "log2OR"], ascending=[True, False])

   # Columns: waterfall by mutation pattern (classic oncoplot look)
   table = table.sort_samples_by_mutations(top=10)

   # Columns: keep groups contiguous, waterfall within each group
   table = table.sort_samples_by_group(
       group_col="subtype", group_order=["LUAD", "LUSC"], top=10
   )

.. note::

   The two axes sort differently *on purpose*, which is why there is no generic
   ``sort_samples(by=...)`` to mirror ``sort_features(by=...)``. A **feature** is
   sorted by a single scalar per gene (a ``feature_metadata`` column such as
   ``freq``). A **sample**, in an oncoplot, is sorted by its mutation *pattern
   across genes* — the waterfall staircase — which is not a single column value,
   so it gets the dedicated ``sort_samples_by_mutations`` /
   ``sort_samples_by_group`` methods instead.

.. note::

   Grouping in an oncoplot only draws clean sections if the rows/columns are
   already **contiguous** by the grouping key. Always ``sort_features`` /
   ``sort_samples_by_group`` *before* ``group_features`` / ``group_samples``.

Somatic interactions and FDR
----------------------------

``PivotTable.somatic_interactions`` tests co-occurrence or mutual exclusivity for
the selected top genes and returns one row for each **unique unordered gene
pair**. The diagonal (``A``--``A``) and mirrored entry (``A``--``B`` versus
``B``--``A``) are not separate biological hypotheses. Benjamini-Hochberg FDR
is therefore calculated over ``n * (n - 1) / 2`` pairs, rather than over every
cell of an ``n`` by ``n`` matrix:

.. code-block:: python

   stats = table.somatic_interactions(top=25)
   significant = stats.loc[stats["is_significant"]]

   figure, stats = table.plot.somatic_interactions(top=25)

This definition intentionally differs from ``maftools::somaticInteractions``,
which applies FDR to directed matrix entries and diagonal cells before
deduplicating the displayed pairs. Raw contingency counts and Fisher
``p_value`` values are comparable under the same input universe; adjusted
``q``-values are not numerically equivalent because the multiple-testing
families differ.

When the table carries an ``ObservationMask``, each pair's contingency table
uses only samples observed for **both** genes (``jointly_observed``); an
unobserved cell is never counted as wild type. A pair with no jointly observed
sample is reported with ``tested=False``, missing ``odds_ratio`` / ``p_value``,
and ``interaction="Not tested"``; it is excluded from the BH family, whose size
is recorded in ``tested_family_size``, and left blank in the heatmap.

Several samples from one patient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every sample counts as independent by default. If a patient contributes several
samples, their shared mutations are counted repeatedly and p-values are usually
too small. ``somatic_interactions`` warns about this and leaves the numbers
unchanged. To test patients instead, merge the samples of each patient first:

.. code-block:: python

   table.sample_metadata["patient_id"] = patient_ids  # one ID per sample
   stats = table.somatic_interactions(top=25, analysis_unit="patient")

* A gene is mutated in a patient if any of the patient's samples carries it, and
  observed if any of them was observed for it. Genes are ranked for ``top`` by
  patient counts, and all count columns are numbers of patients.
* Patient IDs come from the attached ``SampleManifest``, otherwise from
  ``sample_metadata["patient_id"]``. TCGA barcodes are recognised for the
  warning, but never used to merge samples.
* With ``burden_strata``, a patient's burden is the highest ``mutations_count``
  of its samples, because a sum would count shared variants repeatedly. Without
  that column, it is the number of mutated features after merging.
* With ``strata_col``, all samples of a patient must have the same value.

The provenance record of the result holds ``analysis_unit``,
``patient_id_source``, ``sample_count`` and ``patient_count`` when patients are
the unit or have several samples.

See :doc:`burden_confounding` to stratify these tests by mutation burden or a
sample annotation.

Gene length and FLAGS annotation
--------------------------------

Both use bundled data, so they run offline:

.. code-block:: python

   from pymaftools import load_example_table

   table = load_example_table().add_flags_annotation()   # "is_flag_gene"
   table = table.add_mutation_density()                  # "mutation_density_per_kb"
   table.feature_metadata[["is_flag_gene", "mutation_density_per_kb"]].head()

FLAGS marks genes frequently mutated in public exomes (Shyr et al., 2014).
Mutation density is mutated-sample frequency per kb of coding sequence; genes
without a size in the bundled table are ``NaN``.

Per-class variant counts
------------------------

``to_gene_table`` labels every cell with two or more events ``Multi_Hit``.
``MAF.to_variant_class_counts()`` instead returns a
:class:`~pymaftools.core.VariantClassCountTable.VariantClassCountTable` that
keeps the number of events of each variant class: 0, 1, 2, or 3 meaning 3 or
more.

.. code-block:: python

   from pymaftools import MAF, load_example_maf

   maf = load_example_maf("multisample").filter_maf(MAF.nonsynonymous_types)
   counts = maf.to_variant_class_counts()

   counts.decode_cell("BRINP3", counts.columns[0])    # {class: count}
   counts.class_count("Missense_Mutation")            # one class
   truncating = counts.hit_count(counts.TRUNCATING_CLASSES)
   two_hit = truncating >= 2     # candidates only: a MAF has no phasing
   counts.to_summary_table()     # back to class names and Multi_Hit

Cells are encoded values, so sums, means, PCA and similarity on the table raise
and name the conversion to use.

Targeted panels
---------------

``ObservationMask.from_panels()`` marks a gene as observed in a sample only when
that sample's panel covers it, so uncovered cells are not counted as wild type.
Events in cells marked unobserved fail validation.

.. code-block:: python

   import pandas as pd
   from pymaftools import ObservationMask, PivotTable

   # Illustrative data and panel names
   table = PivotTable(
       pd.DataFrame(
           {"S1": ["Missense_Mutation", False], "S2": [False, False]},
           index=["EGFR", "KEAP1"],
       )
   )
   mask = ObservationMask.from_panels(
       features=table.index,
       sample_to_panel={"S1": "large", "S2": "small"},
       panel_to_genes={"large": ["EGFR", "KEAP1"], "small": ["EGFR"]},
   )
   table = table.with_scientific_context(observation_mask=mask)
   table.calculate_feature_frequency()

Kataegis
--------

``MAF.detect_kataegis()`` returns clusters of closely spaced mutations, and
``maf.plot.rainfall()`` marks them for one sample.

.. code-block:: python

   maf = load_example_maf("multisample")
   clusters = maf.detect_kataegis()    # empty DataFrame when none are found
   figure = maf.plot.rainfall(sample=maf["sample_ID"].iloc[0])

Exploratory plots and cohort comparison
---------------------------------------

``PivotTable.plot`` exposes exploratory statistical plots alongside
:meth:`~pymaftools.plot.PivotStatsPlot.PivotStatsPlot.oncoplot`:

.. code-block:: python

   # PCA on a categorical SmallVariationTable needs to_binary=True
   pca_df, explained_var, pca_obj = table.plot.pca(
       color_col="subtype", to_binary=True
   )

   # Annotated group comparison boxplot over sample_metadata columns
   ax = table.plot.boxplot(group_col="subtype", test_col="mutations_count")

At the raw MAF layer, cohort-level summary statistics and two-cohort Fisher
comparisons live directly on :class:`~pymaftools.core.MAF.MAF`:

.. code-block:: python

   stats = maf.summary_stats()
   comparison = maf_luad.compare_cohorts(
       maf_lusc, cohort1_name="LUAD", cohort2_name="LUSC"
   )
   fig = maf_luad.plot.forest(comparison, top=20)

In ``comparison``, ``odds_ratio`` is the odds of a sample being mutated in the
calling cohort (here LUAD) divided by the odds in ``other`` (LUSC): above 1 the
gene is mutated more often in LUAD, below 1 in LUSC. The forest plot names each
side of the 1.0 line. ``PivotTable.mutation_enrichment_test()`` uses the same
direction: an ``odds_ratio`` above 1 favours ``group1`` over ``group2``.

Multi-omics integration
------------------------

Stack several omics layers that share samples into a ``Cohort``:

.. code-block:: python

   from pymaftools import Cohort

   cohort = Cohort("my_cohort")
   cohort.add_table(mutation_table, "mutation")   # PivotTable first, name second
   cohort.add_table(expression_table, "expression")
   cohort.add_table(cnv_table, "cnv")

   cohort = cohort.subset(samples=shared_samples)  # align to shared samples

``Cohort.gene()`` pulls one gene across tables, and ``read_h5(tables=)`` loads
only the tables you name:

.. code-block:: python

   from pymaftools import MAF, Cohort, load_example_maf

   maf = load_example_maf("multisample").filter_maf(MAF.nonsynonymous_types)
   counts = maf.to_variant_class_counts()

   cohort = Cohort("demo")
   cohort.add_table(maf.to_gene_table(), "mutations")
   cohort.add_table(counts.hit_count(), "hit_counts")
   cohort.gene("BRINP3")     # one column per table, one row per sample

   cohort.to_h5("cohort.h5")
   mutations_only = Cohort.read_h5("cohort.h5", tables="mutations")

A symbol is matched against each table's index first, then
``feature_metadata["gene_name"]``.

For full method signatures, see the :doc:`API Reference <api/core>`.
