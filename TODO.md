# Open items

Tracked, not started. Roughly in order of value.

## Robustness

- **Mirror for the data.** Every dataset is downloaded from someone else's public GitHub repository, pinned by commit and
  checksum. If a repository is deleted, that download fails. A release archive or a Zenodo deposit of `data/` would fix it
  (about 560 MB; check each licence in `src/seqlab/datasets.csv` first).
- **Live web services.** `pixi run test-live` has passed here for ENA, NCBI, GEO, UniProt, GTEx, PDB and AlphaFold DB.
  Still to run on a normal network: UCSC `list/chromosomes`, PRIDE, MetaboLights, Ensembl, ENCODE, gnomAD, GDC; and the
  CELLxGENE example, which needs its own package.
- **Projects for the algorithm track.** A01 to A11 have the Rosalind practice bench instead of graded projects.
- **Typed prose in the algorithm notebooks.** Two statements about interactive simulations (A02, A03) depend on slider
  positions and are not tested; see the list at the top of `tests/test_prose_older.py`.

## Simulated where real data would be better

- Notebook 20: ambient RNA and empty droplets are simulated around real cells, because no small public raw droplet matrix
  was found.
- Notebook 25: the second trait for colocalisation is simulated on real genotypes.
- Notebook 29: modification sites and data-independent acquisition use simulated spectra; no small public TMT, phospho or
  DIA file was found.
- Notebook 26: read-pair signatures are illustrated, not called from real alignments.

## Topics still not covered

- Proteomics: protein inference across shared peptides; top-down and native mass spectrometry; cross-linking.
- Metabolomics: annotation from fragment spectra and libraries; isotope tracing and flux.
- Genetics: polygenic scores; Mendelian randomisation; fine-mapping with several causal variants (SuSiE) worked through.
- Single cell: trajectory inference with branches; integration across batches; multi-modal assays (CITE-seq, multiome).
- Long reads: base modifications from raw signal; de novo assembly; phasing.
- Spatial: cell segmentation and deconvolution of spots.

## Dropped

- macOS and Windows. The environment is defined for linux-64 only (use WSL2 on Windows, a Linux container on a Mac).

## Found in the fifth audit round (fixed)

- Pasting a reference solution into a starter file failed with a NameError in 26 of 31 projects. Starter files now import what the references use, and a test pastes every reference and grades it.
- Notebooks 25, 27 and 30 had little worked mathematics. Added: the Bayes factor derivation, diffusion pseudotime (derivation and a real comparison), and the number of RANSAC draws.

## Still open from that round

- Starter files already created in `solutions/` keep their old header. Delete one and run `pixi run project PNN` to get the new imports.

## Sixth round (done)

- Notebooks 26, 28, 29 and 31 now have worked maths: expected evidence at a breakpoint (tested against a simulation), the N50 by hand, the localisation score term by term, and the chance of a checksum clash.
- "Save and grade" clicked in a browser for P03, P27 and P31 (pasted references, full marks) and P28 (untouched starter, 0 with messages).
