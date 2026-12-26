Control burden-driven co-occurrence
===================================

Samples with many mutations can make unrelated genes appear to co-occur in
:meth:`~pymaftools.core.PivotTable.PivotTable.somatic_interactions`. To compare
genes among samples with similar burden, stratify the test:

.. code-block:: python

   from pymaftools import load_example_table

   table = load_example_table()  # bundled TCGA lung table with a "subtype" column

   fisher = table.somatic_interactions(top=15)
   stratified = table.somatic_interactions(
       top=15, burden_strata=4, strata_col="subtype"
   )
   stratified[["gene1", "gene2", "odds_ratio", "adjusted_p_value",
               "interaction", "test_method", "n_strata"]]

``burden_strata`` is the number of mutation-burden quantile bins and
``strata_col`` names a ``sample_metadata`` column; either can be used alone.
With either one, a Mantel-Haenszel test replaces Fisher's exact test.
``n_strata`` is the number of strata that contributed to each pair.

The same arguments draw the heatmap:

.. code-block:: python

   figure, stats = table.plot.somatic_interactions(
       top=15, burden_strata=4, strata_col="subtype"
   )
   figure.savefig("interactions_stratified.png", dpi=200, bbox_inches="tight")

The caption under the title names the test, the strata and the number of samples
or patients, so figures with and without stratification can be told apart.

Stratification adjusts only for the strata supplied. Confounding within a bin
can remain, and many small strata reduce power. Report the arguments used with
the results.
