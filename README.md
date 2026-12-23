# Seqlab: learn sequencing analysis and the maths behind it

Eighteen interactive [marimo](https://marimo.io) notebooks, plus twelve on the algorithms behind them. Each one downloads a small dataset, preprocesses it, takes the
mathematics apart with sliders and step-through widgets, runs the analysis, and draws the figures you would see in a paper.
Every notebook ends with limitations, a quiz and exercises.

The key algorithms are written out in short, readable code. They are for learning: use established tools for real projects.

## Quick start

1. Install [pixi](https://pixi.sh) (one command, no admin rights needed).
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"`
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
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
| `pixi run download` | Fetch all data in advance (about 510 MB) for offline use |
| `pixi run test` | Check the algorithms against brute force or known libraries |
| `pixi run test-notebooks` | Run notebooks and save HTML copies in `build/html`; add numbers to pick some, e.g. `07 14` |
| `pixi run stress` | Run notebooks with all widgets at their extremes (slow) |

## Notebooks

| | Notebook | Maths you can play with | Data |
|---|---|---|---|
| 00 | [Start here](notebooks/00_start_here.py) | Coverage | All analyses and their limitations, searchable |
| 01 | [Probability toolkit](notebooks/01_probability_toolkit.py) | Poisson, negative binomial, likelihood hill with a draggable tangent, FDR, Bayes | Simulated |
| 02 | [Reads, alignment, UMIs](notebooks/02_reads_alignment_umis.py) | Phred, Smith-Waterman, k-mers, library complexity | Yeast RNA-seq, UMI reads |
| 03 | [Variants](notebooks/03_variants.py) | Bayesian genotyping, power, EM for clones | NA12878 with Genome in a Bottle truth |
| 04 | [Copy number, SVs, signatures](notebooks/04_copy_number_sv_signatures.py) | Hidden Markov model, clickable purity-ploidy map, likelihood ratio, NMF | Tumour exome, synthetic signatures |
| 05 | [Populations, assembly, metagenomics](notebooks/05_populations_assembly_metagenomics.py) | Hardy-Weinberg, PCA on points you draw, LD, GWAS, de Bruijn graphs | GEUVADIS genotypes |
| 06 | [RNA library prep](notebooks/06_library_prep.py) | Coverage bias, CPM and TPM, spike-ins, strandedness | Simulated, small RNA reads |
| 07 | [Differential expression](notebooks/07_differential_expression.py) | Size factors, NB regression, shrinkage, GSEA, NNLS | Airway RNA-seq, GEUVADIS, PBMC |
| 08 | [Isoforms and splicing](notebooks/08_isoforms_splicing.py) | EM, splice graph you edit, PSI posterior, beta-binomial test for differential splicing | Human chrX RNA-seq |
| 09 | [Single cell and spatial](notebooks/09_single_cell_spatial.py) | Graph clustering, pseudobulk, velocity ODEs, Moran's I | PBMC 3k, mouse pancreas |
| 10 | [ChIP-seq and motifs](notebooks/10_chipseq_motifs.py) | Cross-correlation, local Poisson, motif EM, IDR, normalisation traps | CTCF ChIP-seq |
| 11 | [ATAC-seq](notebooks/11_atac_nucleosomes.py) | Fragment sizes, V-plots, Tn5 bias, differential accessibility from raw reads | Yeast ATAC-seq, osmotic stress |
| 12 | [Methylation](notebooks/12_methylation.py) | Beta-binomial, smoothing | RRBS |
| 13 | [Hi-C](notebooks/13_hic.py) | ICE, contact decay, eigenvectors, insulation | Neurons; ES cells with and without CTCF |
| 14 | [APEX-seq, CLIP, structure](notebooks/14_apexseq_clip_structure.py) | Reaction-diffusion, moderated t, partition function | Simulated APEX-seq, PCBP1 eCLIP |
| 15 | [Transcription to translation](notebooks/15_transcription_translation_turnover.py) | Traffic flow, read-through past genes and stop codons, binomial mixture, decay kinetics, Fourier | SLAM-seq, Ribo-seq |
| 16 | [Screens, eQTL, multi-omics](notebooks/16_functional_multiomics.py) | Bayes factors, drift, permutation, beta-binomial | HAP1 CRISPR screen, GEUVADIS |
| 17 | [Can you trust it?](notebooks/17_can_you_trust_it.py) | Downsampling, strand odds ratios, variance inflation, match scores | NA12878, airway, yeast RNA-seq, GEUVADIS |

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

**[docs/ANALYSES.md](docs/ANALYSES.md)** lists all 79 analyses with best data, notes, limitations, and how deeply each is covered
(real data, simulation, or concept only).

## Real command-line tools (optional)

The notebooks need no command-line tools. To see what a real workflow looks like, these three scripts use the standard ones.
They need Linux or macOS. On Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install).

```
pixi run -e cli rnaseq      # fastp, Salmon
pixi run -e cli chipseq     # fastp, bowtie2, samtools, MACS3
pixi run -e cli variants    # bwa, samtools, bcftools, scored against Genome in a Bottle
```

## Good to know

- **APEX-seq uses simulated data by default.** Notebook 14 can also download the counts of Fazal et al. 2019 (GSE116008) from
  NCBI GEO, and you then pick the sample columns. That download path is **untested**, because GEO was not reachable when this
  repository was built.
- Data come from public GitHub repositories, pinned to exact commits and checked by checksum. They are cached in `data/`,
  which git ignores. Set the environment variable `SEQLAB_DATA` to keep them elsewhere. The data belong to their authors: see
  the `source` column in `src/seqlab/datasets.csv`.
- Many datasets are subsets made for software testing. They are right for learning, not for new biological conclusions.
- Tested on Linux. The environment also resolves for macOS and Windows with prebuilt packages only, but has not been run there.
- About 8 GB of memory is comfortable. Most notebooks start within 20 seconds; 07 and 16 take about a minute.

## Layout

```
notebooks/   the notebooks (plain Python files, so git diffs are readable): 00-17 analysis, A00-A11 algorithms
src/seqlab/  downloads (data.py), file readers (io.py), a small read mapper (align.py), quiz widget and plot style (ui.py)
src/seqlab/algo/  124 reference solutions, the practice bench and its runner
pipelines/   real-tool shell scripts
docs/        the full table of analyses and limitations
tests/       algorithm checks
tools/       notebook runner, widget stress test, table builder
```
