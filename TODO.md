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

- Notebook 29: ambient RNA and empty droplets are simulated around real cells, because no small public raw droplet matrix
  was found.
- Notebook 11: the second trait for colocalisation is simulated on real genotypes.
- Notebook 37: modification sites and data-independent acquisition use simulated spectra; no small public TMT, phospho or
  DIA file was found.
- Notebook 09: read-pair signatures are illustrated, not called from real alignments.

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
- Notebooks 11, 30 and 41 had little worked mathematics. Added: the Bayes factor derivation, diffusion pseudotime (derivation and a real comparison), and the number of RANSAC draws.

## Still open from that round

- Starter files already created in `solutions/` keep their old header. Delete one and run `pixi run project PNN` to get the new imports.

## Sixth round (done)

- Notebooks 09, 22, 37 and 05 now have worked maths: expected evidence at a breakpoint (tested against a simulation), the N50 by hand, the localisation score term by term, and the chance of a checksum clash.
- "Save and grade" clicked in a browser for P06, P30 and P05 (pasted references, full marks) and P22 (untouched starter, 0 with messages).

## Seventh round (done)

- **Projects for the algorithm track:** A01 to A11, three graded tasks each, on real data where the chapter has any (bacterial genome, Zika genomes, blood cells, yeast, albumin). References are checked against the textbook track's own solutions and against brute force; plain-Python answers pass within the time limit.
- **Data mirror:** `pixi run mirror build DIR` and `check DIR`; `SEQLAB_MIRROR` (a folder or a web address) is used when a source fails, with the same checksums. A public mirror is not set up: that needs a host of yours, and the sources' licences read first.
- **Live service check:** `pixi run test-live` now also writes `live_check.txt`. It still has to be run on your network.
- **Notebook 11, real second trait:** section 6 colocalises seven real pairs of neighbouring genes.
- **Notebook 12 (new) with project P12:** fine-mapping with several causal variants (SuSiE), polygenic scores, Mendelian randomisation, all on GEUVADIS.

## Still open after the seventh round

- **Simulated sections that need data this workspace cannot reach.** Notebook 29 (ambient RNA, empty droplets) needs a raw, unfiltered 10x matrix; the public ones are on cf.10xgenomics.com, which is blocked here. Notebook 37 (phosphosite spectra, DIA) and notebook 09 (read pairs over a real deletion) are likewise still simulated.
- **Read-backed phasing:** the NA12878 truth calls in the repository are mostly unphased, so there is nothing to check a phasing against.
- **Topics not covered:** protein inference, branched trajectories, integration of batches, CITE-seq and multiome, base modifications, spatial segmentation and deconvolution.
- SuSiE here uses a fixed prior and a simple noise estimate; its 95% sets held the planted variant 92% of the time in the notebook's check.

## Eighth round (done)

- **Notebook 31 with project P31:** CITE-seq (two real 10x runs, 14 shared antibodies) and the integration of the two runs, judged with protein gates as labels that do not come from RNA. Covers two of the open topics.
- **Notebook 38 with project P38:** protein inference on the real CPTAC peptide table, decoys included.

## Still open after the eighth round

- **Notebook 29** (ambient RNA, empty droplets): needs a raw 10x matrix from cf.10xgenomics.com, blocked in the workspace where this was built.
- **Notebook 09** (read pairs): the NA12878 reads in the repository hold no structural variant (two pairs with abnormal spacing in 52,000 reads). Still simulated.
- **Notebook 37** (phosphosite spectra, DIA): no small real data found. Still simulated.
- **Read-backed phasing:** no phased truth in the repository.
- **Spatial deconvolution:** data found but not built. YosefLab/scVI-data holds a Slide-seq hippocampus section (6.6 MB) and a single-cell reference (40 MB).
- **Base modifications:** data found but not built. nanoporetech/modkit's test files include a small HG002 modified-base BAM and tumour/normal methylation pileups; they come under Oxford Nanopore's own licence, to be read first.
- **Branched trajectories:** not built; the pancreas data of notebook 30 would serve.
- **A public mirror** needs a host of yours.
- The mutual-nearest-neighbour correction in P31 is the simple form: it does not see a batch shift that lies within the spread of a cell type (tested).

## Ninth round (done)

- **Notebook 32 with project P32:** spatial deconvolution. The Slide-seq file turned out to be cerebellum (by its marker genes), and the only small reference is hippocampus. The notebook measures the methods on mixtures of real reference cells and uses the mismatch to show how a missing cell type is detected.
- **Notebook 30, branched trajectories:** fate probabilities by a forward random walk, checked against the published alpha, beta, delta and epsilon types.

## Still open after the ninth round

- **Spatial deconvolution with a matched reference**: needs a cerebellum single-cell reference small enough to download.
- **Notebooks 29, 09 and 37** still use simulated sections (no reachable small real data; notebook 29 needs cf.10xgenomics.com).
- **Read-backed phasing:** no phased truth in the repository.
- **Base modifications:** data found (nanoporetech/modkit test files, under Oxford Nanopore's own licence); not built.
- **A public mirror** needs a host of yours.

## Live service check (done, 24 December 2026)

Run on the user's own computer (Ubuntu 24.04 under WSL): all 18 checks passed, including the services that could not be tried from the cloud workspace (UCSC, PRIDE, MetaboLights, Ensembl, ENCODE, gnomAD, GDC). The CELLxGENE example is not part of the check.

## Tenth round (done)

- **Data policy made explicit and tested** (`tests/test_data.py`): only `data/.gitkeep` is in git; no dataset or data-like file is committed; a file already in `data/` is not fetched again; a cut download leaves nothing behind; and every source is asked whether its file is still there (`pixi run test-data`).
- **Notebook 29, real raw matrix:** a new section 5 on the 10x PBMC 1k raw matrix (130 MB, from cf.10xgenomics.com). Its numbers were computed on the user's computer.
- Tools that run every notebook now skip a notebook, and say so, when its data cannot be reached from the machine.

## Still open after the tenth round

- **Notebook 29's new section has not been run as a notebook on the real file.** In the cloud it ran end to end on a stand-in file of the same layout, and its computations were run on the real file as a script. Run `pixi run test-notebooks 29` and `pixi run snapshot --update 20` on a machine that can download the file.
- (Done in the eleventh round: saved API answers are no longer in the repository.)

## Eleventh round (done)

- **Web answers are fetched on first use** into `data/api_cache/` and never stored in the repository (`src/seqlab/api_cache/` is gone). `src/seqlab/api_requests.json` lists the 19 requests the course makes; `pixi run download` fetches them in advance and `pixi run test-data` checks that each still answers.
- Checked on the user's computer with live answers: the graders of P04 and P08 give full marks to the references, and the numbers that the tests assert for notebooks 08 and 09 were the same as before (December 2026).
- Tests that depend on ClinVar counts now check ranges, and the pinned-value tool reports a difference in notebooks 04, 08 and 09 as a note, not a failure.

## Still open after the eleventh round

- In the cloud workspace none of the web services answered for the reachability tests (they are skipped there); run `pixi run test-data` on an ordinary network.
- Notebook 29's real-data section: still to be run as a notebook on the real file (`pixi run snapshot --update 20`).

## Twelfth round (done)

- The course is on GitHub (`tshanebuckley/seqlab`); rounds are pushed there instead of sent as zip files.
- The user ran the tests on their own network on 24 December 2026 and reported that all passed, including the reachability tests that are skipped in the cloud workspace.
- README credits the textbook that the algorithm track follows.

## Still open after the twelfth round

- (Done: MIT licence added.)

## Thirteenth round

- **Notebook 42 with project P42 (done):** the gut microbiome on real HMP2 data (1,595 samples, 130 people).
- **A correction to the list of proposed additions.** Several topics proposed as new were already taught: RNA velocity (notebook 19), CRISPR screens and Perturb-seq power (16), ribosome profiling (15), mutational signatures and copy number (04), a GWAS section (05). They are not being added again.

## Candidates that are really new or only simulated so far

- Immune repertoires (TCR and BCR) on real data; notebook 19 has a simulated section.
- Cell-cell communication on real data; simulated in notebook 19.
- Perturb-seq on real data; notebook 43 treats only the number of cells needed.
- Single-cell ATAC and multiome.
- Survival analysis with omics predictors (needs a dataset with follow-up times; the TCGA breast table in the repository has none).
- Co-expression networks.
- Chromatin states from histone marks with a hidden Markov model.
- Heritability from summary statistics.

## Fourteenth round

- Done: notebook 33 and project P33, immune repertoires on real data (immunarch example repertoires of 12 people; Dash et al. receptors of known epitope). Findings kept as they are: no diversity difference between the groups; sharing differs by group, but group and sequencing lane coincide, so it cannot be interpreted; leaving out whole mice costs the nearest-neighbour prediction only a few points.
- Next, in order: cell-cell communication on real data, Perturb-seq on real data, single-cell ATAC and multiome, co-expression networks, chromatin states, survival analysis, heritability from summary statistics.

## Fifteenth round

- Done: notebook 34 and project P34, cell-cell communication on the two CITE-seq blood runs with the CellPhoneDB v5 table. Kept as found: random ligand-receptor pairings are called significant nearly as often as curated ones; calls agree between donors with a Jaccard index near 0.6; receptor RNA is detected in a minority of the cells that carry the protein.
- Next, in order: Perturb-seq on real data, single-cell ATAC and multiome, co-expression networks, chromatin states, survival analysis, heritability from summary statistics.

## Sixteenth round

- Done: notebook 35 and project P35, Perturb-seq on the Papalexi et al. 2021 screen (sceptre example data, 299 genes kept). Kept as found: Welch's t-test gives p < 0.001 about ten times too often on non-targeting guides; 16 of 26 knockouts change two genes or fewer; a fifth to a third of guided cells are escapers.
- GEO cannot be reached from the cloud workspace in this session, so new datasets must come from GitHub-hosted files (or be developed on the user's computer).
- Next, in order: single-cell ATAC and multiome, co-expression networks, chromatin states, survival analysis, heritability from summary statistics.

## Seventeenth round

- Done: notebook 27 and project P27, linking accessible chromatin to genes on matched ATAC-seq and RNA-seq of 16 sorted blood populations. Kept as found: median promoter-gene correlation 0.29; random pairs reach r of 0.7 about eighteen times more often than the textbook formula says; the nearest gene is the best-correlated candidate in 38% of cases.
- Not done: single-cell ATAC or multiome proper. No small dataset is hosted on GitHub; 10x-hosted files are reachable from the user's computer only. Notebook 27 covers the peak-to-gene reasoning on bulk populations and says so.
- Next, in order: co-expression networks, chromatin states, survival analysis, heritability from summary statistics.

## Eighteenth round

- Done at the user's request (clinical and chemoinformatics): notebook 50 and project P50, survival analysis on the TRANSBIG breast cancer series; notebook 55 and project P55, chemoinformatics on the ESOL solubility set. RDKit added to the environment.
- Kept as found: best-of-25 cut-offs give p < 0.05 in about a quarter of shuffles; the 76-gene signature has a cross-validated concordance near 0.68 against about 0.9 in-sample; hazard ratios differ before and after five years; a fingerprint forest predicts solubility worse than four descriptors; every model is worse on a scaffold split.
- Still open from the earlier list: co-expression networks, chromatin states, heritability from summary statistics, single-cell ATAC proper. Further clinical or chemical topics not yet covered: diagnostic test evaluation (ROC, calibration), trial design and subgroup analysis, virtual screening and docking, drug-target data (ChEMBL).

## Nineteenth round

- Done: notebook 45 and project P45, co-expression networks on GEUVADIS expression. Kept as found: correlations are 4.6 times wider than chance; known complexes are recovered with AUROC 0.94, but removing even one principal component drops that to 0.78 and erases the mitochondrial ribosome; module membership agrees poorly between halves of the samples.
- Still open: chromatin states, heritability, single-cell ATAC proper; diagnostic test evaluation, subgroup analysis, virtual screening, ChEMBL.
- Done in the same round: notebook 28 and project P28, chromatin states with a from-scratch hidden Markov model on the ChromHMM sample data. Kept as found: BIC never stops improving with more states; two random starts agree on about half of the marked bins.
- Still open: heritability, single-cell ATAC proper; diagnostic test evaluation, subgroup analysis, virtual screening, ChEMBL.

## Twentieth round

- Done: notebook 13 and project P13, heritability. Real: cis-heritability of 301 chromosome-18 genes (mean 0.17; shuffled control 0.00 with spread 0.04; an invented ancestry-only trait gets 0.52 without correction). Simulated and labelled as such: traits on the real genotypes for LD score regression, which is right on average and useless per trait at n = 445.
- Still open: single-cell ATAC proper; diagnostic test evaluation, subgroup analysis, virtual screening, ChEMBL.

## Twenty-first round

- Done: notebook 51 and project P51, diagnostic tests and risk models (S100B after brain haemorrhage; Pima diabetes model with separate validation set). Kept as found: the S100B against NDKA difference has an interval including zero; Youden's index falls from 0.44 to 0.38 out of sample; the seven-measurement diabetes model validates well (slope 0.95), and adding 25 invented noise columns drops the slope to about 0.4.
- Still open: single-cell ATAC proper; subgroup analysis in trials, virtual screening, ChEMBL.

## Twenty-second round

- Done: notebook 52 and project P52, a randomised trial and its subgroups (indomethacin trial, 602 patients). Kept as found: 13 of 16 characteristics show 'significant in one subgroup, not the other' and none has a significant interaction; in re-randomised null trials about 30% show a subgroup with 'significant benefit' and about 55% a 'significant' interaction.
- Still open: single-cell ATAC proper; virtual screening, ChEMBL.

## Twenty-third round

- Done: notebook 56 and project P56, virtual screening on the MUV and Tox21 screens. Kept as found: enrichment at 1% varies from 4 to 32 across query sets on one assay; the cross-validated model beats similarity by 1.7 to 2.8 times, and the notebook says why that comparison is not fair.
- Model scores and similarity runs are cached under data/chem; the first run of the notebook takes a few minutes.
- Still open: single-cell ATAC proper; ChEMBL drug-target data.
- Audit of cross-references between notebooks (105 of them): two were wrong and are fixed. Notebook 34 said spatial data were in notebooks 22 and 32 (28 is long-read isoforms; now 09 and 35); notebook 56 said protein structures were in notebook 15 (now 18). A test now checks that every referenced notebook exists, though not that the topic matches.

## Twenty-fourth round

- Renumbered every analysis notebook into the thematic order: Foundations 01-05, DNA 06-14, RNA 15-21, Chromatin 22-27, Single cell 28-34, Proteins/metabolites/microbes 35-40, Integration 41-43, Clinical and chemical 44-48. Projects, snapshots, tests, the analyses table, the README and the reading map follow the same numbers.
- `tools/renumber.py` with `tools/order.json` does the whole job in one pass, so inserting a notebook later is one command. Two false positives it produced the first time (the colocalisation prior `p12` and a slider label) are fixed, and the tool now also remaps notebook ids passed to test helpers.
- The craft notebooks were split, as asked: design and power, public data APIs and reproducible workflows sit in Foundations; "Can you trust this result?" moved to the end of the DNA group, after the variant notebooks it builds on.

## Twenty-fifth round

- Fixed what the renumbering missed: every notebook's own title still carried its old number, since `ui.header("NN · ...")` was not in the rule list. The rule is there now, and all 60 titles agree with their file names.
- Notebook 57, dose-response curves, the first of the gaps from the overview: the four-parameter logistic derived from mass action, a profile interval for EC50 against the symmetric one, what fixing an asymptote costs, relative potency and the parallelism test, LD50 from counts by the binomial likelihood, EC50 across six runs of one assay, and hormesis as a case the model cannot represent. Project P57, five real datasets from the `drc` package.
- Still to add: protein structure analysis, observational causal inference, meta-analysis across studies, selection and the molecular clock, a small sequence CNN compared honestly with a PWM.

## Twenty-sixth round

- Notebook 39, protein structures: parsing a PDB file by column, contact maps as a picture of the fold, backbone dihedrals from first principles with a Ramachandran plot, the Kabsch superposition derived from the SVD, and crystal B-factors set against the spread of an NMR ensemble. Ubiquitin has been solved both ways, and the two experiments rank the residues differently: they agree about the C-terminal tail and disagree about the loop next to the hydrophobic patch. Project P39.
- RCSB PDB and AlphaFold DB are refused from this workspace's network, so the structures come from copies in the ProDy and Biopython test suites on GitHub. Comparing a predicted model with both experiments is left as the last exercise.
- Renumbering the notebook into the proteins group caught two bugs in `tools/renumber.py`: a rule that would have rewritten `N50`, the assembly statistic, in the algorithms notebook, and a second mermaid rule that double-applied because rules run one after another over the whole text. There is one mermaid rule again, and it only matches a node id that is followed by a label, an arrow or the end of the line.
- Still to add: observational causal inference, meta-analysis across studies, selection and the molecular clock, a small sequence CNN compared honestly with a PWM.

## Twenty-seventh round

- A machine learning group at 45 to 48, built on omics data rather than the usual toy sets. The clinical and chemical notebooks moved to 49 to 54.
  - **45 Machine learning on omics data.** With 526 measurements on 150 tumours, shuffled labels are separated perfectly in sample, so an in-sample fit says nothing. Feature selection outside the folds scores 0.72 on shuffled labels against 0.52 inside, and the damage is worst for a small panel. The tuning leak is real but eight times smaller.
  - **46 Regularised regression.** Ridge from the SVD with effective degrees of freedom, the lasso written by coordinate descent and checked against scikit-learn, and the instability of sparsity: two columns correlated at 0.995 are kept one-or-the-other two thirds of the time, and only 6 genes of a 43-gene signature survive 80% of bootstraps. Predicting protein from mRNA has a median R² of 0.05, with a third of proteins worse than their own mean.
  - **47 Trees, forests and importance.** The same forest scores 0.72 on random folds, 0.57 keeping each person whole and 0.49 holding out a clinical centre. A pure-noise continuous column ranks in the top ten by impurity importance while its binary twin ranks near the bottom, which is cardinality, not information.
  - **48 Sequence models.** A convolution over one-hot DNA is a PWM scan; the gradients through max pooling are derived and checked against finite differences; a filter trained from random noise becomes the CTCF motif and matches an EM-derived PWM to within 0.001 of AUC. GC content alone separates peaks from random background at 0.77 and from shuffled peaks at exactly 0.50.
- `tools/renumber.py` was dry-run first, as it should be: the audit found the Tox21 assay name `SR-p53`, which the rules correctly leave alone.
- Still to add: observational causal inference, meta-analysis across studies, selection and the molecular clock.

## Twenty-eighth round

- Notebook 53, causal inference from observational data, slotted after trials and subgroups. The question is whether antibiotics cause gut dysbiosis in the HMP2 cohort, and the same data give four answers: naive +0.134, standardised on diagnosis +0.108, inverse probability weighting +0.108, and each person as their own control +0.040.
- The negative control outcome is the part worth keeping: antibiotics at a visit are associated with dysbiosis at the *previous* visit by +0.070, which cannot be causal, so more than half of the adjusted estimate is residual confounding. Subtracting it leaves about what the within-person design found by an unrelated route.
- The estimators are checked first on a simulation whose effect is 0.100: weighting returns 0.103, coarse stratification 0.121, and the naive difference 0.311.
- Weighting cost three quarters of the effective sample size (371 of 1,595), which the notebook reports rather than hiding.
- The README's notebook tables were rebuilt by group, since the machine learning notebooks had been sorted into the integration group without a heading of their own.
- Still to add: meta-analysis across studies, selection and the molecular clock.

## Twenty-ninth round

- Notebook 54, meta-analysis, after causal inference. Inverse-variance pooling is derived as the minimum-variance combination, then Q, DerSimonian-Laird tau squared and I squared, random effects, weighted meta-regression and Egger's test, each written from scratch.
- The BCG trials have I squared of 92 per cent, and latitude explains essentially all of it: the slope is -0.0278 per degree and residual I squared falls to 0, so the right summary is where the vaccine works rather than a pooled number.
- The magnesium trials are the cautionary case. Fourteen small trials pool to an odds ratio of 0.40; the 58,050-patient trial says 1.06; all sixteen pool to 1.01 under fixed effects and **0.50 under random effects**. Random effects are not the cautious default when the heterogeneity comes from bias in small studies, and the notebook says so.
- The HMP2 centres from notebook 53 are meta-analysed as four small studies, which is the usual omics situation: I squared 46 per cent with a heterogeneity p of 0.13, so nothing is established either way, and pooling four confounded estimates gives a precise confounded estimate.
- Three datasets added from the metadat package: the BCG trials, 37 passive-smoking studies and the magnesium trials.
- Still to add: selection and the molecular clock.

## Thirtieth round

- Notebook 14, selection and the molecular clock, placed with the variant notebooks. Counting synonymous sites from the genetic code, Nei-Gojobori path averaging, the Jukes-Cantor correction derived from the substitution model, and dN/dS checked against simulated sequences with a known answer (0.1, 0.3 and 1.0 all recovered).
- Twenty Zika genomes with complete polyproteins give dN/dS = 0.053 over 3,423 codons, with twelve windows from 0.003 to 0.209 and none above 1. The clock, fitted by regressing pairwise distance on summed sampling dates, gives 1.10e-3 substitutions per site per year and an ancestor in late 2013, both matching the published figures.
- The honest part: the regression's p-value is around 1e-10 but the 190 pairs come from 20 genomes. Resampling genomes gives a five-year interval for the ancestor, and one resample in 200 placed it in the year 94, because the date is a ratio of two fitted numbers. The notebook reports the median and percentiles and explains why the mean is meaningless.
- **A latent bug in `tools/renumber.py` was found by the pre-flight audit and fixed.** The analyses-table rule only matched rows whose field after the notebook number was a quoted string, so the 80 rows that use a constant for the last field had been skipped by every renumber since the first. Their numbers were still in the original ordering. Composing all six mappings restored them, and each one was checked against the destination notebook's title before the change was applied. The rule now matches the number by its own quotes.
- The audit also caught a stale `p24` in the colocalisation task text, which should have read `p12`, left over from the first renumber.

## Thirty-first round

- An audit of every cross-reference in the repository, after six rounds of renumbering. Checked: each notebook's own title, the rows behind its Limits section, the project its panel opens, each project module's declared id and notebook stem, the analyses rows, the snapshots, the README links and rows, the reading map's nodes and edges, and the datasets.
- Most of what the first pass flagged was the audit script's own fault: parentheses in a project brief defeating a regex, the algorithms notebooks having their own README table and sitting outside the reading map, and notebook 24 building its dataset names with an f-string. Notebooks 01 and A00 have no analyses rows because they ask for none.
- Two real findings. Four Spt5 ChIP-seq datasets were registered but referenced nowhere, so they were costing a reachability check each for nothing; they are removed, and the download figure in the README is now 810 MB over 125 datasets. The marimo session cache under `notebooks/__marimo__` holds files named for notebooks that have since been renumbered, but it is gitignored scratch and regenerates, so it is left alone.
- **The durable fix is `tests/test_consistency.py`**, 120 checks that run in a second and cover exactly the class of damage the renumbers caused and the other tests missed. Each one was mutation-tested: changing a notebook's title, its limitations id, its panel's project id, or orphaning a dataset each make it fail.
