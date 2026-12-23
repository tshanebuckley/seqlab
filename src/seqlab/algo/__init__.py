"""Bioinformatics algorithms: reference solutions, checks and a practice bench for the Rosalind textbook track."""
from importlib import import_module

for _c in range(1, 12): import_module(f"{__name__}.ch{_c:02d}")

from .core import PROBLEMS  # noqa: E402  (filled by the imports above)

CHAPTERS = {1: "Where does replication begin?", 2: "Which DNA patterns act as clocks?", 3: "How do we assemble genomes?", 4: "How do we sequence antibiotics?",
            5: "How do we compare sequences?", 6: "Are there fragile regions in genomes?", 7: "Which animal gave us SARS?", 8: "How did yeast become a wine maker?",
            9: "How do we find disease mutations?", 10: "Why is HIV so hard to vaccinate against?", 11: "Was T. rex just a big chicken?"}
NOTEBOOKS = {1: "A01_replication_origins", 2: "A02_motif_search", 3: "A03_genome_assembly", 4: "A04_peptide_puzzles", 5: "A05_alignment", 6: "A06_rearrangements",
             7: "A07_trees", 8: "A08_clustering", 9: "A09_burrows_wheeler", 10: "A10_hidden_markov_models", 11: "A11_mass_spectra"}
PROBLEMS = dict(sorted(PROBLEMS.items(), key=lambda x: (x[1].chapter, x[0])))
