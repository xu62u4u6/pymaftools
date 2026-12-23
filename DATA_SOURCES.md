# Bundled Data Sources

The project license covers pymaftools source code. Bundled third-party and
derived datasets remain subject to their upstream data-use, attribution, and
redistribution terms. Review those terms before redistributing a wheel or
source archive.

| File | Source and transformation | SHA-256 |
| --- | --- | --- |
| `cytoBand.txt` | UCSC Genome Browser hg38 cytoband table, stored as the four-column interval/name/stain format consumed by the TCGA CNV readers. | `ce1b6033a5243e7c5022660b952d2ec33243e307e909afcaeec1894641a5208f` |
| `ensembl_gene_sizes.tsv` | Genome-wide Ensembl gene-size table: 41,825 gene symbols with `ensembl_gene_id`, `transcript_length` and `cds_length` (`cds_length` is empty for 21,966). Same layout as written by `load_gene_sizes()` (`scripts/download_gene_sizes.py`), which queries Ensembl BioMart on primary-assembly chromosomes and keeps one transcript per symbol (longest CDS, otherwise longest transcript). Added in commit `7734181` (2026-11-24); the Ensembl release and download date were not recorded. | `fc3d4cd9ef091fa4e204b8568c4f1921cdcaee1f7f6e5964689348706889fa76` |
| `flags_genes.json` | Top 20 FLAGS genes from Shyr et al. (2014), *BMC Medical Genomics* 7:64, Table S1; the file records the article and correction DOIs. | `6bdd3c4575e12e8f5f3205316ea13921f305f68653b1842053d17db6f5717d4d` |
| `variant_classification_aliases.json` | Mapping maintained in this repository from non-GDC `Variant_Classification` labels (e.g. Funcotator, Oncotator) to the GDC MAF vocabulary. | `d68a4f0702a44db4c03c8be29e54fea7157a7ea11254ca6ca4173c7350667ce3` |
| `protein_domains.csv` | Tabular conversion of the `protein_domains.RDs` data distributed by the Bioconductor `maftools` project. | `03742f68e3fcda9f719bb6963ea5a84e656d586d52c34600f460a6d9e1e96335` |
| `example_multisample.maf` | Derived subset of public, open-access TCGA-LUAD/LUSC masked somatic mutation data from the NCI Genomic Data Commons. | `60945b00d5313e685ea2c7a0f3b86ce20121824956715ddd6067a6b3f1ba25f1` |
| `example_single_sample.maf` | Derived single-aliquot subset of the same GDC mutation source. | `850ff09e13ab05fbb9afcc76aa22866e69b636d88e4e150fd36a85f6b59c0165` |
| `example_tcga_lung_mutation_grouped.h5` | Derived TCGA lung mutation table used by documentation and plot tests. Built from GDC mutation data and package metadata operations. | `3518d7c63b2306238ca325234975bc34648a703f87453499e62803ac00ae7fa5` |

## Test Fixtures (source archive only)

`tests/data/maf_sources/` holds small slices of public cBioPortal datahub
(TCGA open-access) and Bioconductor maftools example MAFs, plus files derived
from them in the GDC and Funcotator layouts. They are not installed with the
wheel. Provenance and rebuild steps: `tests/data/maf_sources/README.md` and
`scripts/build_maf_source_fixtures.py`.

## Upstream References

- NCI Genomic Data Commons: <https://portal.gdc.cancer.gov/>
- GDC data-use policies: <https://gdc.cancer.gov/access-data/data-access-processes-and-tools>
- Ensembl BioMart: <https://www.ensembl.org/biomart/martview>
- UCSC hg38 database downloads: <https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/>
- Bioconductor maftools: <https://bioconductor.org/packages/maftools>
- cBioPortal datahub: <https://github.com/cBioPortal/datahub>

## Runtime Caches

`pymaftools/data/ensembl_gene_map.tsv` is a generated Ensembl BioMart cache. It
is ignored by Git and is not included in release artifacts; its contents and
checksum depend on the Ensembl response at download time. Delete it or call the
relevant loader with `force=True` to refresh it.

## Reproducibility Limitation

The existing example MAF and HDF5 files predate a checked-in GDC manifest, so
their exact file UUID/accession set and transformation command cannot currently
be reconstructed from the repository alone. `scripts/download_demo_samples.py`
and `scripts/build_cohort.py` document the current reproducible workflow, but
they must not be presented as the exact lineage of these older fixtures. A
future fixture refresh should commit the GDC manifest, case list, generation
command, upstream release/build identifiers, and updated checksums together.
