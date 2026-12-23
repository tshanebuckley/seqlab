"""P21: identify and quantify proteins. A small search engine on real spectra, and a spike-in experiment with a known answer."""
import random
import re

import numpy as np
import pandas as pd
from scipy import stats

from .. import data, io, omics
from ..ui import bh
from .core import cases, close, project, threshold

MONO = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841, T=101.04768, C=160.03065, L=113.08406, I=113.08406, N=114.04293, D=115.02694,
            Q=128.05858, K=128.09496, E=129.04259, M=131.04049, H=137.05891, F=147.06841, R=156.10111, Y=163.06333, W=186.07931)
WATER, PROTON = 18.010565, 1.007276          # C above already carries the +57.02146 of carbamidomethylation

P = project("P21", "Identify and quantify proteins",
            "Part one: write the pieces of a peptide search engine and run it on real spectra that contain bovine serum albumin. "
            "Part two: yeast lysate was spiked with 48 human proteins at two concentrations. Find the proteins that changed. "
            "The truth is known, so the grader counts how many spiked proteins you find and how many yeast proteins you accuse wrongly.", "21_proteomics")


@P.task(2, "Return the monoisotopic mass of a peptide: the sum of its residue masses (MONO in seqlab.projects.p21, where cysteine already carries carbamidomethyl) plus one water.",
        "A peptide bond releases water, so the chain has one water in total: H on one end and OH on the other.",
        cases(lambda s: peptide_mass(s), [("PEPTIDE",), ("LVNELTEFAK",), ("C",), ("YICDNQDTISSK",)]))
def peptide_mass(sequence):
    return sum(MONO[a] for a in sequence) + WATER


@P.task(3, "Digest a protein with trypsin: cut after K or R, but not when the next residue is P. Return the sorted set of peptides with at most `missed` missed cleavages "
           "and a length from `shortest` to `longest`.",
        "Find the cut positions first. A peptide with m missed cleavages runs from one cut to the cut m + 1 places further on.",
        cases(lambda *a: digest(*a), lambda: [("MKWVTFISLLLLFSSAYSRGVFRR", 0, 1, 50), ("AKPRAKRPGK", 1, 1, 50), (bsa(), 1, 6, 30), (bsa(), 2, 7, 25)]))
def digest(protein, missed=1, shortest=6, longest=30):
    cuts = [0] + [i + 1 for i in range(len(protein) - 1) if protein[i] in "KR" and protein[i + 1] != "P"] + [len(protein)]
    return sorted({protein[cuts[i]:cuts[j]] for i in range(len(cuts) - 1) for j in range(i + 1, min(i + 2 + missed, len(cuts))) if shortest <= cuts[j] - cuts[i] <= longest})


@P.task(3, "Return the m/z of the singly charged b and y ions of a peptide, as one sorted array. b ions are prefixes (residue masses + one proton); "
           "y ions are suffixes (residue masses + water + one proton). Leave out the whole peptide.",
        "np.cumsum over the residue masses gives every prefix. A suffix is the total minus a prefix.",
        cases(lambda s: fragment_mz(s), [("PEPTIDE",), ("LVNELTEFAK",), ("GK",)]))
def fragment_mz(sequence):
    prefix = np.cumsum([MONO[a] for a in sequence])
    return np.sort(np.r_[prefix[:-1] + PROTON, prefix[-1] - prefix[:-1] + WATER + PROTON])


def _spectra():
    r = np.random.default_rng(0); out = []
    for n in (0, 1, 5, 40):
        out.append((np.sort(r.uniform(100, 800, n)), np.sort(r.uniform(100, 800, 12)), 0.5))
    t = fragment_mz("LVNELTEFAK"); out.append((np.sort(np.r_[t[::2] + 0.3, r.uniform(100, 1200, 30)]), t, 0.5)); return out


@P.task(2, "Count how many theoretical m/z values have an observed peak within `tolerance`. `observed` is sorted.",
        "np.searchsorted finds, for each theoretical value, where it would go among the observed ones. Its neighbours on both sides are the only candidates.",
        cases(lambda *a: count_matches(*a), _spectra, same=lambda a, b: int(a) == int(b), label=lambda a: f"{len(a[0])} peaks against {len(a[1])} ions"))
def count_matches(observed, theoretical, tolerance):
    if len(observed) == 0: return 0
    i = np.clip(np.searchsorted(observed, theoretical), 1, len(observed) - 1) if len(observed) > 1 else np.zeros(len(theoretical), int)
    nearest = np.minimum(np.abs(observed[i] - theoretical), np.abs(observed[i - 1] - theoretical))
    return int((nearest <= tolerance).sum())


def _scores():
    r = np.random.default_rng(1); out = []
    for nt, nd in ((80, 10), (200, 100), (30, 0), (50, 50)):
        out.append((r.integers(2, 14, nt).tolist(), r.integers(0, 6, nd).tolist(), 0.05))
    return out + [([9, 8, 7, 3, 2], [3, 2], 0.01), ([1, 1], [5, 5, 5], 0.05)]


@P.task(3, "Target-decoy filtering. Return the lowest score threshold c for which (decoys scoring ≥ c) / (targets scoring ≥ c) is at most `alpha`. "
           "If no threshold with at least one target passes, return None.",
        "Try each distinct target score from the lowest up. The first that passes is the answer.",
        cases(lambda *a: fdr_threshold(*a), _scores, same=lambda a, b: a == b, label=lambda a: f"{len(a[0])} targets, {len(a[1])} decoys, alpha {a[2]}"))
def fdr_threshold(target_scores, decoy_scores, alpha=0.05):
    t, d = np.asarray(target_scores), np.asarray(decoy_scores)
    for c in sorted(set(t.tolist())):
        if (d >= c).sum() / (t >= c).sum() <= alpha: return c
    return None


def bsa(): return next(iter(io.read_fasta(data.fetch("bsa_fasta")).values()))


def shuffled_decoy(protein, seed=0):
    """Shuffle the residues between cleavage sites, so that every decoy peptide has the mass of a real one."""
    r = random.Random(seed); out = []
    for piece in re.findall(r".*?[KR]|.+$", protein):
        core = list(piece[:-1]); r.shuffle(core); out.append("".join(core) + piece[-1])
    return "".join(out)


def search(spectra, protein, seed=0, ppm=10, tolerance=0.5, peaks=60, parts=(digest, peptide_mass, fragment_mz, count_matches)):
    """Score every MS2 spectrum against the peptides of the protein and of one shuffled decoy. Returns one row per spectrum that had a candidate."""
    digest_, mass_, fragments_, count_ = parts
    target = digest_(protein, 1, 6, 30); decoy = sorted(set(digest_(shuffled_decoy(protein, seed), 1, 6, 30)) - set(target))
    db = [(p, "target") for p in target] + [(p, "decoy") for p in decoy]; masses = np.array([mass_(p) for p, _ in db]); rows = []
    for k, s in enumerate(spectra):
        if s["level"] != 2 or not s["charge"]: continue
        neutral = (s["precursor_mz"] - PROTON) * s["charge"]
        candidates = np.flatnonzero(np.abs(masses - neutral) / neutral * 1e6 <= ppm)
        if len(candidates) == 0: continue
        strongest = np.sort(s["mz"][np.argsort(-s["intensity"])[:peaks]])
        score, best = max((count_(strongest, fragments_(db[c][0]), tolerance), -c) for c in candidates)
        rows.append(dict(spectrum=k, rt=s["rt"], peptide=db[-best][0], kind=db[-best][1], score=score, charge=s["charge"], mz=s["precursor_mz"]))
    return pd.DataFrame(rows)


def _spike(fn):
    X, protein, is_ups = omics.load_cptac(); q = fn(X.copy(), protein.copy())
    q = pd.Series(q).dropna(); hits = q.index[q < 0.05]; truth = hits.str.contains("ups", case=False)
    found, wrong = int(truth.sum()), int((~truth).sum())
    score = 1.0 if found >= 12 and wrong <= 1 else 0.5 if found >= 8 and wrong <= 3 else 0.0
    return score, f"{found} spiked proteins found and {wrong} yeast proteins wrongly called at q < 0.05, out of {len(q)} tested. Full marks need at least 12 and at most 1."


@P.task(7, "Spike-in analysis. `log2` is a peptide table (rows peptides, columns 6A_7 6A_8 6A_9 6B_7 6B_8 6B_9, NaN where not measured) and `protein` names the protein of each peptide. "
           "Return a pandas Series of q-values (Benjamini-Hochberg) indexed by protein, for the difference between condition 6B and 6A.",
        "Keep peptides seen at least twice in each condition. Subtract each run's median. Summarise each protein by the median of its peptides per run. "
        "Then a t-test per protein. With three runs a side, shrinking each protein's variance toward the typical variance helps a lot (notebook 07).",
        _spike)
def spike_in_analysis(log2, protein):
    a, b = [c for c in log2 if c.startswith("6A")], [c for c in log2 if c.startswith("6B")]
    keep = (log2[a].notna().sum(1) >= 2) & (log2[b].notna().sum(1) >= 2)
    x = log2[keep] - log2[keep].median()                                           # same median in every run
    prot = x.groupby(protein[keep]).median()
    na, nb = prot[a].notna().sum(1), prot[b].notna().sum(1); ok = (na >= 2) & (nb >= 2)
    prot, na, nb = prot[ok], na[ok], nb[ok]
    diff = prot[b].mean(1) - prot[a].mean(1); df = na + nb - 2
    var = ((na - 1) * prot[a].var(1) + (nb - 1) * prot[b].var(1)) / df
    prior, prior_df = var.median(), 4                                              # moderate: pull each variance toward the median
    shrunk = (prior_df * prior + df * var) / (prior_df + df)
    t = diff / np.sqrt(shrunk * (1 / na + 1 / nb))
    return pd.Series(bh(2 * stats.t.sf(np.abs(t), df + prior_df)), index=prot.index)
