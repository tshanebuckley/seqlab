# Open items

Tracked, not started. Roughly in order of value.

## Robustness

- **Mirror for the data.** Every dataset is downloaded from someone else's public GitHub repository, pinned by commit and
  checksum. If a repository is deleted, that download fails. A release archive or a Zenodo deposit of `data/` would fix it
  (about 540 MB; check each licence in `src/seqlab/datasets.csv` first).
- **Other platforms.** Only Linux has been run. The environment resolves for macOS and Windows; run `pixi run test` and
  `pixi run snapshot` there. Snapshot values that depend on linear algebra may differ in the last digits or in sign.
- **Live web services.** `pixi run test-live` has passed here for ENA, NCBI, GEO, UniProt, GTEx, PDB and AlphaFold DB.
  Still to run on a normal network: UCSC `list/chromosomes`, PRIDE, MetaboLights, Ensembl, ENCODE, gnomAD, GDC; and the
  CELLxGENE example, which needs its own package.
- **Static prose.** Snapshots pin computed values and the numbers in sentences built from them. Numbers typed directly into
  the text of notebooks 01 to 17 and A01 to A11 were checked by hand in earlier audits but are not tested. Notebooks 18 to 23
  have such tests (`tests/test_notebook_claims.py`).
- **Projects for the algorithm track.** A01 to A11 have the Rosalind practice bench instead of graded projects.

## Topics not covered

- Proteomics: data-independent acquisition, isobaric labels (TMT), post-translational modifications.
- Metabolomics: LC-MS peak picking and retention-time alignment.
- Genetics: fine-mapping and colocalisation; interpretation of structural variants.
- Transcriptomics: pseudotime; long-read isoforms.
- Single cell: calling cells from empty droplets on a raw matrix; ambient RNA on real (not simulated) contamination.
- Practice: experimental design and power as its own notebook; reproducible workflows (Nextflow or Snakemake, containers).
