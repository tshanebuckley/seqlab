# Seqlab: learn sequencing analysis and the maths behind it

Fifty-seven interactive [marimo](https://marimo.io) notebooks, plus twelve on the algorithms behind them. Each one downloads a small dataset, preprocesses it, takes the
mathematics apart with sliders and step-through widgets, runs the analysis, and draws the figures you would see in a paper.
Every notebook ends with limitations, a quiz and exercises, and notebooks 01 to 57 and A01 to A11 each end with a small graded project.

The key algorithms are written out in short, readable code. They are for learning: use established tools for real projects.

## Quick start

1. Install [pixi](https://pixi.sh) (one command, no admin rights needed).
   - Linux (or WSL2 on Windows): `curl -fsSL https://pixi.sh/install.sh | sh`
2. In this folder, run:

```
pixi run start
```

The first run installs the environment (about 1 GB). Then your browser opens the start page.

The maths sections use [wigglystuff](https://github.com/koaning/wigglystuff) widgets: derivations you step through, formulas with
draggable numbers, play buttons for iterative algorithms, and points you drag on charts. The derivations and formula maps need an
internet connection to draw; without one, open the text version below each.

| Command | What it does |
|---|---|
| `pixi run start` | Open the start page |
| `pixi run lab` | Browse and edit all notebooks |
| `pixi run read` | Browse as read-only apps, code hidden |
| `pixi run download` | Fetch all data in advance (about 810 MB) for offline use |
| `pixi run test` | Check the algorithms against brute force or known libraries |
| `pixi run test-notebooks` | Run notebooks and save HTML copies in `build/html`; add numbers to pick some, e.g. `07 14` |
| `pixi run stress` | Run notebooks with all widgets at their extremes (slow) |
| `pixi run snapshot` | Run every notebook and compare its numbers with the recorded ones |
| `pixi run test-data` | Ask every data source and web service whether it still answers |
| `pixi run test-live` | Make one small real request to each web service of notebook 04 |
| `pixi run project P10` / `pixi run grade P10` | Start a graded project / mark it |
| `pixi run problem BA1A` / `pixi run check BA1A` | Start a Rosalind problem / test your solution |

## Notebooks

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 00 | [Start here](notebooks/00_start_here.py) | Coverage | All analyses and their limitations, searchable |

### Foundations

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 01 | [Probability toolkit](notebooks/01_probability_toolkit.py) | Poisson, negative binomial, likelihood hill with a draggable tangent, FDR, Bayes | Simulated |
| 02 | [Reads, alignment, UMIs](notebooks/02_reads_alignment_umis.py) | Phred, Smith-Waterman, k-mers, library complexity | Yeast RNA-seq, UMI reads |
| 03 | [Design and power](notebooks/03_design_and_power.py) | Non-central t, depth against replicates, variance components, pairing, randomised blocks, winner's curse | Airway RNA-seq, simulation |
| 04 | [Public data APIs](notebooks/04_public_data_apis.py) | Requests, coordinates, paging, structures | ENA, NCBI, UCSC, UniProt, GTEx, PDB, PRIDE, MetaboLights (fetched on first use) |
| 05 | [Reproducible workflows](notebooks/05_reproducible_workflows.py) | Dependency graphs, staleness, checksums, cache keys, lock files, a real Snakefile | This repository |

### DNA and genetic variation

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 06 | [Variants](notebooks/06_variants.py) | Bayesian genotyping, power, EM for clones | NA12878 with Genome in a Bottle truth |
| 07 | [Copy number, SVs, signatures](notebooks/07_copy_number_sv_signatures.py) | Hidden Markov model, clickable purity-ploidy map, likelihood ratio, NMF | Tumour exome, synthetic signatures |
| 08 | [Variant interpretation](notebooks/08_variant_interpretation.py) | Codons, HGVS, NMD, conservation, Bayes for evidence, frequency bound | ClinVar records and structure of HBB |
| 09 | [Structural variants](notebooks/09_structural_variants.py) | Read-pair signatures, reciprocal overlap, gene and enhancer content, reading-frame rule | ClinVar SVs at the β-globin cluster |
| 10 | [Populations, assembly, metagenomics](notebooks/10_populations_assembly_metagenomics.py) | Hardy-Weinberg, PCA on points you draw, LD, GWAS, de Bruijn graphs | GEUVADIS genotypes |
| 11 | [Fine-mapping and colocalisation](notebooks/11_finemapping_colocalisation.py) | Approximate Bayes factors, credible sets and their coverage, conditional analysis, coloc | GEUVADIS eQTLs; second trait simulated |
| 12 | [Several causal variants, polygenic scores, Mendelian randomisation](notebooks/12_susie_scores_mr.py) | Sum of single effects, credible sets with purity, clumping and ridge scores out of sample and across populations, Wald ratio | GEUVADIS genotypes and expression |
| 13 | [Heritability](notebooks/13_heritability.py) | Variance components and relatedness between strangers, Haseman-Elston regression and maximum likelihood, a shuffled control, ancestry faking heritability, why sample size matters, LD score regression | Cis-heritability of 301 genes on chromosome 18 (GEUVADIS); simulated traits on the real genotypes for LD score regression |
| 14 | [Selection and the molecular clock](notebooks/14_selection_and_clock.py) | Counting synonymous sites from the genetic code, path averaging between codons, the Jukes-Cantor correction derived, dN/dS checked against simulation, and dating an outbreak's ancestor by regressing pairwise distance on sampling times | 20 Zika virus genomes from 2013 to 2016, with their sampling dates and places |
| 15 | [Can you trust it?](notebooks/15_can_you_trust_it.py) | Downsampling, strand odds ratios, variance inflation, match scores | NA12878, airway, yeast RNA-seq, GEUVADIS |

### RNA

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 16 | [RNA library prep](notebooks/16_library_prep.py) | Coverage bias, CPM and TPM, spike-ins, strandedness | Simulated, small RNA reads |
| 17 | [Differential expression](notebooks/17_differential_expression.py) | Size factors, NB regression, shrinkage, GSEA, NNLS | Airway RNA-seq, GEUVADIS, PBMC |
| 18 | [Isoforms and splicing](notebooks/18_isoforms_splicing.py) | EM, splice graph you edit, PSI posterior, beta-binomial test for differential splicing | Human chrX RNA-seq |
| 19 | [Single cell and spatial](notebooks/19_single_cell_spatial.py) | Graph clustering, pseudobulk, velocity ODEs, Moran's I | PBMC 3k, mouse pancreas |
| 20 | [APEX-seq, CLIP, structure](notebooks/20_apexseq_clip_structure.py) | Reaction-diffusion, moderated t, partition function | Simulated APEX-seq, PCBP1 eCLIP |
| 21 | [Transcription to translation](notebooks/21_transcription_translation_turnover.py) | Traffic flow, read-through past genes and stop codons, binomial mixture, decay kinetics, Fourier | SLAM-seq, Ribo-seq |
| 22 | [Long-read isoforms](notebooks/22_long_read_isoforms.py) | N50, intron chains, known / fragment / novel, truncation, EM | Nanopore direct RNA and cDNA, chromosome 22 |

### Chromatin and regulation

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 23 | [ChIP-seq and motifs](notebooks/23_chipseq_motifs.py) | Cross-correlation, local Poisson, motif EM, IDR, normalisation traps | CTCF ChIP-seq |
| 24 | [ATAC-seq](notebooks/24_atac_nucleosomes.py) | Fragment sizes, V-plots, Tn5 bias, differential accessibility from raw reads | Yeast ATAC-seq, osmotic stress |
| 25 | [Methylation](notebooks/25_methylation.py) | Beta-binomial, smoothing | RRBS |
| 26 | [Hi-C](notebooks/26_hic.py) | ICE, contact decay, eigenvectors, insulation | Neurons; ES cells with and without CTCF |
| 27 | [Linking peaks to genes](notebooks/27_linking_peaks_to_genes.py) | Accessibility and expression in the same samples, promoter and distal correlations, why related samples break the textbook p-value, an empirical null, false links by distance, nearest gene against best-correlated gene | ATAC-seq (451,283 peaks) and RNA-seq of 16 sorted human blood cell types (Corces et al. 2016) |
| 28 | [Chromatin states](notebooks/28_chromatin_states.py) | Combinations of histone marks, a hidden Markov model with on/off emissions fitted by Baum-Welch, naming states by enrichment, what transitions add, two cell types compared, how many states and how stable | ENCODE marks on chromosome 11 in GM12878 and K562 (ChromHMM sample data) |

### Single cell and spatial

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 29 | [Single-cell clean-up](notebooks/29_single_cell_cleanup.py) | Poisson doublet rate, simulated doublets, mixture model for ambient RNA | PBMC 3k (contamination simulated) |
| 30 | [Pseudotime](notebooks/30_pseudotime.py) | Neighbour graphs, shortest paths, root choice, cell-cycle confounding, branches | Mouse pancreas development |
| 31 | [CITE-seq and the integration of batches](notebooks/31_cite_seq_integration.py) | Antibody tags against RNA, centred log-ratio, gating, mixing and purity, mutual nearest neighbours | Two 10x runs of blood cells with 14 shared antibodies |
| 32 | [Spatial deconvolution](notebooks/32_spatial_deconvolution.py) | Mixture model per bead, least squares against a Poisson fit, accuracy against depth, a reference that lacks the tissue's cell types | Slide-seq beads (cerebellum) and a single-cell reference (hippocampus) |
| 33 | [Immune repertoires](notebooks/33_immune_repertoires.py) | Clonality and Hill numbers, rarefaction, public receptors and convergent recombination, a disease comparison confounded with the sequencing lane, predicting a receptor's target from sequence distance | T-cell receptor repertoires of 12 people; 1,924 paired receptors of known epitope from 78 mice |
| 34 | [Cell-cell communication](notebooks/34_cell_communication.py) | Ligand-receptor scores and the label-shuffle test, a random-pair control showing what the p-value means, agreement between two donors, receptor RNA against surface protein | Two CITE-seq blood runs; the CellPhoneDB v5 interaction table |
| 35 | [Perturb-seq](notebooks/35_perturb_seq.py) | Assigning guides to cells, on-target RNA, testing the test on non-targeting guides, agreement between guides, a pathway recovered from knockout profiles, escaper cells and diluted effects | CRISPR knockout screen in THP-1 cells with single-cell readout (Papalexi et al. 2021, sceptre example data) |

### Proteins, metabolites and microbes

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 36 | [Proteomics](notebooks/36_proteomics.py) | Masses, digestion, b and y ions, target-decoy FDR, moderated t | BSA LC-MS/MS run, CPTAC spike-in |
| 37 | [Proteomics II](notebooks/37_proteomics_ptm_tmt_dia.py) | Search-space growth, site-determining ions, ratio compression, precursor purity, co-elution | A real MS1 scan; simulated spectra |
| 38 | [Protein inference](notebooks/38_protein_inference.py) | Shared peptides, protein groups, parsimony, error rate at the protein level, summarising peptides | CPTAC study 6 peptide table with decoys and spiked proteins |
| 39 | [Protein structures](notebooks/39_protein_structures.py) | Reading a PDB file by column, contact maps and the fold, backbone dihedrals and a Ramachandran plot, secondary structure from angles and why it falls short, Kabsch superposition derived from the SVD, crystal B-factors against the spread of an NMR ensemble | Ubiquitin by X-ray (1UBI) and by NMR (2K39, 15 models), and the HIV capsid C-terminal domain (1A8O) |
| 40 | [Metabolomics](notebooks/40_metabolomics.py) | Formulas from mass, adducts, QC RSD, PQN, batch correction, pseudoreplication | LC-MS run, MTBLS79 (cow and sheep heart) |
| 41 | [LC-MS features](notebooks/41_lcms_features.py) | Mass traces, peak width and area, comparison with OpenMS, RANSAC alignment | Two LC-MS runs with OpenMS feature lists |
| 42 | [The gut microbiome](notebooks/42_microbiome.py) | Compositions, Shannon diversity, Bray-Curtis and principal coordinates, PERMANOVA with the person as the unit, per-species tests on log-ratios | HMP2: 1,595 stool samples from 130 people with and without inflammatory bowel disease |

### Integration and networks

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 43 | [Screens, eQTL, multi-omics](notebooks/43_functional_multiomics.py) | Bayes factors, drift, permutation, beta-binomial | HAP1 CRISPR screen, GEUVADIS |
| 44 | [Multi-omics](notebooks/44_multi_omics.py) | RV coefficient, MFA, confounded correlation, leakage, interaction | Breast tumours (TCGA subset), nutrimouse |
| 45 | [Co-expression networks](notebooks/45_coexpression_networks.py) | Gene-gene correlation against chance, known complexes as a yardstick, what removing broad components gains and destroys, soft thresholds and topological overlap, modules and their stability | GEUVADIS expression, 445 lymphoblastoid cell lines |

### Machine learning

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 46 | [Machine learning on omics data](notebooks/46_learning_and_leakage.py) | Why an in-sample fit is vacuous when p > n, AUC as a rank sum, feature selection inside against outside the folds measured on shuffled labels, the tuning leak, learning curves, balanced accuracy against the right baseline | TCGA breast cohort: 150 training and 70 held-out samples, mRNA, miRNA and protein |
| 47 | [Regularised regression](notebooks/47_regularised_regression.py) | Ridge in closed form and its shrinkage from the SVD, effective degrees of freedom, soft thresholding and the lasso by coordinate descent, the elastic net, bootstrap stability of a signature, predicting protein from mRNA | TCGA breast cohort: 200 mRNA and 142 proteins on 150 tumours |
| 48 | [Trees, forests and importance](notebooks/48_trees_and_importance.py) | Gini impurity and the split rule, depth and interactions, bagging and out-of-bag samples, boosting as stagewise fitting, impurity against permutation importance with a noise control, validation by person and by centre | HMP2 inflammatory bowel disease: 1,158 stool samples from 92 people, 87 species |
| 49 | [Sequence models](notebooks/49_sequence_models.py) | One-hot encoding, a PWM scan as a convolution, max pooling, gradients through the maximum derived and checked, training a filter from noise until it becomes the CTCF motif, the GC-content trap | CTCF ChIP-seq on chr20 and chr21, with matched and shuffled backgrounds |

### Clinical and chemical

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 50 | [Survival analysis](notebooks/50_survival_analysis.py) | Censoring and Kaplan-Meier, log-rank test, Cox regression, the best-cut-off trap, a 76-gene signature judged by cross-validation, effects that change over follow-up | Breast cancer series with time to metastasis (Desmedt et al. 2007) |
| 51 | [Diagnostic tests](notebooks/51_diagnostic_tests.py) | Thresholds, ROC curves, bootstrap intervals and paired comparison of markers, optimism of a chosen threshold, predictive values and prevalence, calibration in new patients, overfitting, decision curves | S100B and NDKA after brain haemorrhage (Turck et al. 2010); diabetes in Pima women (Smith et al. 1988) |
| 52 | [Trials and subgroups](notebooks/52_trials_and_subgroups.py) | What randomisation buys, absolute and relative effects, re-randomisation test, forest plot of subgroups, interaction tests, how often chance produces a subgroup finding, baseline risk, predictive biomarkers | Randomised trial of indomethacin to prevent pancreatitis after ERCP (Elmunzer et al. 2012) |
| 53 | [Causal inference from observational data](notebooks/53_causal_inference.py) | Confounding and the propensity score derived, standardisation, inverse probability weighting with positivity and effective sample size, each person as their own control, a negative control outcome that measures residual bias, the E-value | HMP2: 1,595 stool samples from 130 people, antibiotic use against dysbiosis |
| 54 | [Meta-analysis](notebooks/54_meta_analysis.py) | Inverse-variance pooling derived, Q, tau squared and I squared, random effects, meta-regression that explains 92 per cent heterogeneity with one covariate, funnel plots and Egger's test | Thirteen BCG vaccine trials, 37 passive-smoking studies, 16 magnesium trials, and the HMP2 centres |
| 55 | [Chemoinformatics](notebooks/55_chemoinformatics.py) | SMILES and molecular graphs, descriptors and the rule of five, Morgan fingerprints, Tanimoto similarity, activity cliffs, property models, random against scaffold split, distance to the training set | Measured water solubility of 1,128 compounds (ESOL, Delaney 2004) |
| 56 | [Virtual screening](notebooks/56_virtual_screening.py) | Ranking a library by similarity or by a model, enrichment and BEDROC against AUC, how much the query set matters, discoveries counted by scaffold, turning a ranking into a testing budget | MUV screens (Rohrer and Baumann 2009) and Tox21 assays |
| 57 | [Dose-response curves](notebooks/57_dose_response.py) | The four-parameter logistic from mass action, profile against standard-error intervals for EC50, what fixing an asymptote costs, relative potency and parallelism, LD50 from counts by the binomial likelihood, EC50 between runs of one assay, hormesis | Ryegrass roots, two herbicides on *Sinapis alba*, budworm mortality, an androgen-receptor assay run six times, lettuce (drc package datasets) |

## Algorithms: the textbook track

Twelve more notebooks follow [Bioinformatics Algorithms](https://www.bioinformaticsalgorithms.org/) by Compeau and
Pevzner, and carry a practice bench for all **124 problems** of its
[Rosalind track](https://rosalind.info/problems/list-view/?location=bioinformatics-textbook-track): write a function,
test it against a reference solution on random datasets, then run it on the real dataset and paste the answer back.

| # | Notebook | Ideas | Worked on |
|---|---|---|---|
| A00 | [Algorithms](notebooks/A00_algorithms.py) | How the bench works; every problem in one table | — |
| A01 | [Replication origins](notebooks/A01_replication_origins.py) | Skew, frequent words with mismatches, neighbourhoods | *H. influenzae*, *B. fragilis* |
| A02 | [Motif search](notebooks/A02_motif_search.py) | Entropy, profiles, greedy, randomised, Gibbs | Yeast promoters |
| A03 | [Genome assembly](notebooks/A03_genome_assembly.py) | de Bruijn graphs, Eulerian paths, repeats, contigs | *H. influenzae* |
| A04 | [Antibiotic sequencing](notebooks/A04_peptide_sequencing.py) | Branch and bound, leaderboard, convolution | Tyrocidine spectra |
| A05 | [Alignment](notebooks/A05_alignment.py) | One table, four alignments; affine gaps; linear space | Human globins |
| A06 | [Rearrangements](notebooks/A06_rearrangements.py) | Breakpoints, 2-break distance, shared k-mers | Zika genomes |
| A07 | [Trees](notebooks/A07_trees.py) | Limb lengths, UPGMA, neighbour joining, parsimony | 34 Zika genomes |
| A08 | [Clustering](notebooks/A08_clustering.py) | k-means, soft k-means, hierarchical | PBMC 3k single cells |
| A09 | [Suffix arrays and BWT](notebooks/A09_burrows_wheeler.py) | Tries, suffix arrays, BWT, backward search | Yeast chromosome I |
| A10 | [Hidden Markov models](notebooks/A10_hidden_markov_models.py) | Viterbi, forward-backward, Baum-Welch, profile HMMs | *H. influenzae* GC |
| A11 | [Mass spectra](notebooks/A11_mass_spectra.py) | Peptide vectors, spectral dictionaries, modifications | Simulated spectra |

```bash
pixi run problem BA1A                      # write solutions/BA1A.py and print the Rosalind link
pixi run check BA1A                        # test it on ten random datasets
pixi run solve BA1A ~/Downloads/rosalind_ba1a.txt
```

## Graded projects

Notebooks 01 to 57 each end with a project: four to seven functions to write, with an autograder. Small functions are checked
against a reference on several inputs. The larger tasks are graded on real data or against a known truth (ClinVar's own
annotations, published cell types, planted doublets, spiked-in proteins, simulated effects) rather than against one "right"
implementation, so a different but sound method earns full marks.

| Project | You write | Graded on |
|---|---|---|
| P01 A small statistics toolkit | Negative binomial, dispersion by maximum likelihood, Benjamini-Hochberg, Bayes' rule | Simulated counts with known dispersion |
| P02 Reads, alignment and molecules | Phred, Smith-Waterman score, UMI molecules, library size | Reference on random sequences |
| P03 Design and power | Power, sample size, variance of a mean, RNA-seq power, randomised blocks | statsmodels; balance and randomness of your layout |
| P04 From an accession to data | Request builder, table and JSON readers, coordinate conversion, residues near the haem iron | Answers of six services, fetched on first use |
| P05 A workflow engine in miniature | Run order, staleness, file checksum, cache key | Properties of your answers on two pipelines |
| P06 Genotypes from reads | Genotype likelihoods and posteriors, detection power, Ts/Tv | Genome in a Bottle calls |
| P07 Copy number and signatures | Purity formulas and their inverse, signature exposures | Simulated tumours with known exposures |
| P08 What does this variant do? | Coding sequence, coding position, consequence, protein change, frame | Agreement with ClinVar on its HBB variants (about 1,450) |
| P09 Structural variants | Read-pair signature, reciprocal overlap, genes hit, exon-deletion frame, fusion frame | Real ClinVar variants and a real gene model |
| P10 Population genetics | Allele frequency, Hardy-Weinberg, LD, PCA | 445 GEUVADIS genotypes: separation of populations |
| P11 Fine-mapping and colocalisation | Marginal effects, Bayes factors, posterior probabilities, credible sets, coloc | Coverage of your credible sets in simulations on real genotypes |
| P12 Beyond one causal variant | Single-effect regression, sum of single effects, clumping, ridge, Wald ratio, inverse-variance weighting | Planted causal variants on real genotypes |
| P13 Estimating heritability | Relatedness matrix, Haseman-Elston regression, maximum likelihood on a grid, LD scores, LD score regression | Genotypes and expression of chromosome 18 in 445 people (GEUVADIS) |
| P14 Selection and the clock | Counting synonymous and non-synonymous sites and differences, the Jukes-Cantor correction, dN/dS, a distance matrix and the pairwise clock | 20 dated Zika genomes, 3,423 codons each |
| P15 Can you trust it? | Binomial thinning, Gini coefficient, strand bias, variance inflation | Statistical properties of your downsampling |
| P16 Units of expression | CPM, TPM, FPKM, spike-in slope | Reference on random counts |
| P17 Differential expression | Size factors, dispersion, a test for every gene, enrichment score | Simulation: true and false discoveries |
| P18 Isoforms and splicing | EM for shared reads, TPM, PSI and its interval | Simulated reads with known shares |
| P19 Single cells | Normalise, pseudobulk, Moran's I, clustering | Agreement with published cell types (PBMC 3k) |
| P20 Enrichment, crosslinks and base pairs | Log enrichment, crosslink sites, binomial test, Nussinov folding | Reference; folding checked by exhaustive search |
| P21 Turnover and translation | Half-life, labelling fraction, three-base periodicity, translation efficiency | Reference on simulated series |
| P22 Long-read isoforms | Introns from CIGAR, N50, chain classification, compatible transcripts, snapping | Real nanopore alignments |
| P23 Peaks and motifs | Poisson enrichment, local background, log-odds matrix, motif scan | Planted motif sites |
| P24 ATAC-seq quality | Tn5 shift, fragment classes, TSS enrichment, fraction in peaks | Reference on simulated fragments |
| P25 Methylation | Bisulfite conversion, CpG calls, beta-binomial, a replicate-aware test | Simulation: false positive rate and power |
| P26 Hi-C contact maps | Distance decay, observed/expected, ICE, compartments, insulation | Simulated maps with known bias and compartments |
| P27 Linking regulatory elements to genes | Counts per million, nearest start site, row-wise correlation, empirical p-values, share of false links | Matched ATAC-seq and RNA-seq of 16 sorted blood cell types |
| P28 Segmenting the genome into chromatin states | Emission log-probabilities, forward pass, Viterbi path, enrichment of states at features, run length | Nine chromatin marks on chromosome 11 in two cell lines (ENCODE) |
| P29 Clean a single-cell dataset | Doublet simulation and score, ambient estimate and removal | Planted doublets and added soup in real cells |
| P30 Pseudotime | Neighbour graph, graph distance, pseudotime, gene trends | Agreement with the known stages of pancreas development |
| P31 Proteins on the cell surface, and two batches | Centred log-ratio, mixing, purity, mutual nearest neighbours, correction | Two real runs: mixing must rise while protein-defined types stay apart |
| P32 What is in each spot? | Reference profiles, least squares, Poisson fit by EM, spatial coherence | Beads of known content made from real cells |
| P33 Reading an immune repertoire | Hill numbers, rarefaction by formula, Morisita-Horn overlap, edit distance, nearest neighbour from another animal | Real repertoires of 12 people; receptors of known target from 78 mice |
| P34 Scoring who talks to whom | Means per cell type, complexes by their scarcest subunit, ligand-receptor scores, the label-shuffle test, Jaccard index | Blood cells of two donors with protein-gated cell types; CellPhoneDB pairs |
| P35 Reading a Perturb-seq screen | Guide assignment, normalisation, calibration on non-targeting guides, effect profiles, a pathway score for single cells | Real CRISPR knockout screen, 20,729 cells (Papalexi et al. 2021) |
| P36 Identify and quantify proteins | Peptide mass, digestion, fragments, matching, FDR threshold, spike-in analysis | Real spectra; spiked proteins found and yeast proteins wrongly called |
| P37 Modifications, labels, mixed spectra | Modified forms, site-determining ions, localisation score, precursor purity, ratio compression, isotope correction | A real MS1 scan; reference |
| P38 Which proteins were in the sample? | Unique peptides, protein groups, parsimony, protein error rate, protein ratio | Real peptide table: any cover no larger than the greedy one |
| P39 Reading a protein structure | Parsing fixed-width coordinates, a contact map, the torsion angle, Kabsch superposition, per-residue RMSF and B-factors as displacements | Ubiquitin solved by X-ray and by NMR, and the HIV capsid C-terminal domain |
| P40 Quality control in metabolomics | ppm, adducts, carbon count, RSD, PQN, batch correction, per-animal test | QC precision reached on 172 real runs |
| P41 LC-MS features | Chromatogram, peak bounds, area, feature finder, robust alignment | Recall of OpenMS's features; recovery of a known warp |
| P42 A microbiome study, done carefully | Shannon, Bray-Curtis, principal coordinates, centred log-ratio, pseudo-F, permutation test between people | Simulated null studies: the test must not find effects that are not there |
| P43 Screens and eQTLs | Guide fold changes, gene scores, regression test, permutation p, allelic imbalance | Reference; regression checked against statsmodels |
| P44 Integrate omics layers | Block scaling, RV, joint factors, leak-free cross-validation, two-way ANOVA | Subtype separation; chance accuracy on shuffled labels |
| P45 Building a co-expression network | Correlation matrix, removing principal components, AUROC by ranks, soft-threshold adjacency, topological overlap, module eigengene | Expression of 2,673 genes in 445 cell lines (GEUVADIS) |
| P46 Validating a classifier on omics data | A t statistic, a ranking, the AUC as a rank sum, cross-validation with selection inside or outside the folds, a nested estimate and balanced accuracy | TCGA breast cohort, three omics layers |
| P47 Ridge, lasso and the elastic net | Standardising, ridge in closed form, shrinkage from the singular values, soft thresholding, the lasso by coordinate descent and out-of-sample R² | TCGA breast cohort, mRNA against protein |
| P48 Trees, forests and importance | Gini impurity, the best split, a recursive tree, subject-aware folds and permutation importance | HMP2 microbiome, Crohn's disease against not |
| P49 A sequence model, by hand | One-hot encoding, convolution, the forward pass, hand-derived gradients and a training loop | CTCF ChIP-seq peaks against background |
| P50 Survival analysis with omics predictors | Kaplan-Meier, log-rank test, Cox partial likelihood, concordance index, the cut-point search | 198 breast cancer patients with follow-up, clinical variables and 76 genes |
| P51 Is this test any good? | Sensitivity and specificity, ROC curve and AUC, predictive values, calibration table, prevalence shift, net benefit | Blood biomarkers in 113 patients; a diabetes model developed in 200 women and validated in 332 |
| P52 Reading a randomised trial | Risk difference, relative risk with interval, standardised difference, interaction test, Holm correction | Indomethacin against placebo in 602 patients (Elmunzer et al. 2012) |
| P53 Does an exposure cause the outcome? | Shannon diversity, propensity scores, inverse probability weighting, standardisation over strata, a within-person estimate and the E-value | HMP2 antibiotic use and gut dysbiosis |
| P54 Combining evidence across studies | Log risk ratios, inverse-variance pooling, Q with DerSimonian-Laird tau squared and I squared, random effects, weighted meta-regression and Egger's test | BCG, passive smoking and magnesium trials |
| P55 Molecules as data | Rule of five, Tanimoto similarity, least squares, activity cliffs, scaffold split | 1,128 molecules with measured solubility (ESOL) |
| P56 Ranking a compound library | Enrichment factor, similarity search, hit curve, BEDROC, scaffold counts, and a scoring function graded on a real screen | MUV and Tox21 screens with 30 actives among 15,000 molecules |
| P57 Reading a dose-response curve | The four-parameter logistic, a least-squares fit, a profile interval for EC50, a shared Hill slope for two compounds, and LD50 from counts | Five real assays: ryegrass, Sinapis alba, budworms, an androgen-receptor assay, lettuce |
| A01 Find where a genome starts to copy itself | Skew minimum, frequent words with mismatches on both strands, clumps | The whole H. influenzae genome |
| A02 Find a motif nobody told you about | Profile, most probable word, motif search | Planted motifs: share of copies found |
| A03 Assemble a genome from its words | De Bruijn graph, Eulerian path, contigs | 30,000 letters of a real genome |
| A04 Sequence a cyclic peptide | Cyclic spectrum, score, leaderboard sequencing | Noisy spectrum of tyrocidine B1 |
| A05 Align two sequences three ways | Global score, local alignment with traceback, affine gaps | Two Zika genomes; any optimal alignment accepted |
| A06 How far have two genomes been shuffled | Breakpoints, 2-break distance, shared words | Two Zika genomes |
| A07 Trees from distances and from sequences | Limb length, neighbour joining, parsimony score | Trees up to 80 leaves, rebuilt exactly |
| A08 Cluster real cells three ways | Farthest-first centres, Lloyd's k-means, soft assignments | 2,638 blood cells; numerical stability |
| A09 The index behind every read mapper | Suffix array, inverse transform, backward search | 10,000 letters of yeast chromosome I |
| A10 Decode a hidden Markov model | Viterbi, likelihood, posterior | 20,000 letters of a genome: plain probabilities underflow |
| A11 Match a spectrum to a protein | Peptide vector, best piece of a protein, chance of a score | Bovine serum albumin |

Work in the panel at the end of the notebook, or in your own editor:

```bash
pixi run project P36        # writes solutions/P36.py with empty functions and prints the brief
pixi run grade P36          # runs the checks and prints marks and feedback per function
```

Hints and reference solutions are in the notebook panel. Your files in `solutions/` are ignored by git.

**[docs/ANALYSES.md](docs/ANALYSES.md)** lists all 138 analyses with best data, notes, limitations, and how deeply each is covered
(real data, simulation, or concept only).

## Real command-line tools (optional)

The notebooks need no command-line tools. To see what a real workflow looks like, these three scripts use the standard ones.
A fourth command, `pixi run -e cli workflow`, runs the RNA-seq steps as a Snakemake workflow (`workflows/Snakefile`); add `-n` for a dry run.

```
pixi run -e cli rnaseq      # fastp, Salmon
pixi run -e cli chipseq     # fastp, bowtie2, samtools, MACS3
pixi run -e cli variants    # bwa, samtools, bcftools, scored against Genome in a Bottle
```

## Good to know

- **APEX-seq uses simulated data by default.** Notebook 20 can also download the counts of Fazal et al. 2019 (GSE116008) from
  NCBI GEO, and you then pick the sample columns. That download path is **untested**, because GEO was not reachable when this
  repository was built.
- **Results are pinned.** `pixi run snapshot` runs every notebook and compares the values each one computes, and the numbers in
  the sentences built from them, with those recorded in `tests/snapshots/`. A difference means data or code changed what a
  notebook says. After an intended change, record again with `pixi run snapshot --update`. Recorded on Linux.
- Open items are listed in [TODO.md](TODO.md).
- **Notebooks 04, 08 and 09 ask web services.** Each answer is fetched on first use and kept in `data/api_cache/`; nothing is
  stored in the repository. Later runs use the saved copies. Databases are updated, so counts can drift between downloads.
  Every service answered as expected from an ordinary network in December 2026; the CELLxGENE example is the only one not checked.
  `pixi run test-live` asks every one of these services for real from your machine, one small request each, and prints which
  calls work. Add names to check only some, such as `pixi run test-live ucsc ensembl gnomad`.
- **Notebook 29 uses both simulated and real droplets.** Ambient RNA and empty droplets are first simulated on top of real cells, where the truth is known, and then examined in a real raw 10x matrix (a 130 MB download).
- Data come from public sources (mostly GitHub repositories pinned to exact commits, and 10x Genomics for one raw matrix) and are checked by checksum. They are cached in `data/`,
  which git ignores. Set the environment variable `SEQLAB_DATA` to keep them elsewhere. Nothing in `data/` is committed: git keeps only the placeholder `data/.gitkeep`. A file that is already there is never fetched again. `pixi run test-data` asks every source for the first kilobyte of its file and reports each as ok, gone, changed or unreachable; the test suite does the same and fails when a source reports a file gone or changed. `pixi run mirror build DIR` makes a second copy with checksums; set `SEQLAB_MIRROR` to that folder (or to a web address serving it) and it is used whenever a source fails. The data belong to their authors: see
  the `source` column in `src/seqlab/datasets.csv`.
- Many datasets are subsets made for software testing. They are right for learning, not for new biological conclusions.
- **Linux only.** The environment is defined for linux-64. On Windows use [WSL2](https://learn.microsoft.com/windows/wsl/install); on a Mac use a Linux container or virtual machine.
- About 8 GB of memory is comfortable. Most notebooks start within 20 seconds; 07 and 16 take about a minute.

## Layout

```
notebooks/   the notebooks (plain Python files, so git diffs are readable): 00-57 analysis, A00-A11 algorithms
src/seqlab/  downloads (data.py), file readers (io.py), a small read mapper (align.py), quiz widget and plot style (ui.py)
src/seqlab/algo/  124 reference solutions, the practice bench and its runner
src/seqlab/projects/  the 68 graded projects (p01.py to p57.py, a01.py to a11.py), the autograder (core.py) and the notebook panel
src/seqlab/api.py, api_requests.json  polite web requests cached in data/api_cache/, and the list of requests the course makes
src/seqlab/omics.py  loaders for the proteomics, metabolomics and multi-omics tables
pipelines/   real-tool shell scripts
workflows/   the RNA-seq steps as a Snakemake workflow
docs/        the full table of analyses and limitations
tests/       algorithm checks, project graders, readers, the numbers quoted in the notebooks, where data lives and whether its sources answer
tools/       notebook runner, widget stress test, snapshot check, live service check, data source check, mirror builder, table builder
```

## Credits

- **The algorithm track follows a textbook.** Notebooks A00 to A11 take their order of topics, chapter by chapter, from
  [*Bioinformatics Algorithms: An Active Learning Approach*](https://www.bioinformaticsalgorithms.org/) by Phillip Compeau and
  Pavel Pevzner, and the 124 practice problems are those of its
  [Rosalind textbook track](https://rosalind.info/problems/list-view/?location=bioinformatics-textbook-track). The explanations,
  figures, reference solutions and graded projects here were written for this course; no text or figures are taken from the
  book. The book and its free online lectures are the place to learn the material properly, and this track is meant to be
  used alongside them.
- **The data belong to their authors.** Every dataset is downloaded from its public source, never redistributed here.
  `src/seqlab/datasets.csv` names the source of each file.
- **Methods are credited where they are taught.** Each notebook names the papers and tools its method comes from, and its
  last exercise lists the real tools to use in practice.

## Licence

The code and text of this repository are under the [MIT licence](LICENSE). The datasets are not part of the repository and keep the licences of their sources.
