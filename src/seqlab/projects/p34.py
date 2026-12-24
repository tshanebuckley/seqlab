"""P34: from peptides to proteins."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P34", "Which proteins were in the sample?",
            "A mass spectrometer identifies peptides, and many peptides occur in more than one protein. Count the peptides that are unique to each protein, group the proteins that cannot be told apart, "
            "find a smallest set of proteins that explains every peptide, see how the error rate grows from peptides to proteins, and summarise peptide ratios into a protein ratio.", "34_protein_inference")

TRUE_LOG2_RATIO = float(np.log2(0.74 / 0.25))          # the spiked human proteins: 0.74 against 0.25 fmol per microlitre


def load_peptides():
    """The MaxQuant peptide table of CPTAC study 6 (yeast with 48 spiked human proteins, two concentrations, three runs each). One row per peptide:
    `proteins` (tuple of every protein that contains it), `razor` (the one protein MaxQuant assigns it to), `decoy`, `contaminant`, `pep` (posterior error probability), `spiked`,
    and log2 intensities in six columns (A1–A3 low, B1–B3 high; NaN where not measured)."""
    d = pd.read_csv(data.fetch("cptac_peptides"), sep="\t", low_memory=False); cols = [c for c in d.columns if c.startswith("Intensity ")]
    out = pd.DataFrame(dict(sequence=d["Sequence"], razor=d["Leading razor protein"], decoy=d["Reverse"].eq("+"), contaminant=d["Potential contaminant"].eq("+"), pep=d["PEP"], groups=d["Protein group IDs"].astype(str)))
    out["proteins"] = [tuple(sorted(p.split(";"))) if isinstance(p, str) else (r,) for p, r in zip(d["Proteins"], d["Leading razor protein"])]
    out["spiked"] = out.razor.str.contains("ups", case=False)
    for c, name in zip(cols, ("A1", "A2", "A3", "B1", "B2", "B3")): out[name] = np.log2(d[c].replace(0, np.nan))
    return out


def mapping(table):
    """peptide → set of proteins, for the real (not decoy, not contaminant) peptides of a table from load_peptides()."""
    t = table[~table.decoy & ~table.contaminant]; return {s: set(p) for s, p in zip(t.sequence, t.proteins)}


TOY = {"p1": {"A"}, "p2": {"A", "B"}, "p3": {"B", "C"}, "p4": {"C", "D"}, "p5": {"D"}, "p6": {"E", "F"}, "p7": {"E", "F"}, "p8": {"G"}, "p9": {"G", "H"}}


def _maps():
    full = mapping(load_peptides()); keys = sorted(full); return [(TOY,), ({"x": {"only"}},), ({k: full[k] for k in keys[::7]},), (full,)]


@P.task(3, "`peptides` maps each identified peptide to the set of proteins that contain it. Return a dictionary from every protein that occurs to the number of peptides that map to it alone (0 if it has none).",
        "One pass over the peptides; initialise every protein at 0.", cases(lambda m: unique_counts(m), _maps, label=lambda a: f"{len(a[0]):,} peptides"))
def unique_counts(peptides):
    out = {p: 0 for proteins in peptides.values() for p in proteins}
    for proteins in peptides.values():
        if len(proteins) == 1: out[next(iter(proteins))] += 1
    return out


@P.task(4, "Two proteins that contain exactly the same identified peptides cannot be told apart. Return the list of protein groups: each group a sorted tuple of the proteins that share one set of peptides, the list sorted. A protein with its own set is a group of one.",
        "Build protein → frozenset of its peptides, then collect the proteins by that set.",
        cases(lambda m: protein_groups(m), _maps, same=lambda a, b: sorted(tuple(sorted(g)) for g in a) == sorted(tuple(sorted(g)) for g in b), label=lambda a: f"{len(a[0]):,} peptides"))
def protein_groups(peptides):
    has = defaultdict(set)
    for pep, proteins in peptides.items():
        for p in proteins: has[p].add(pep)
    same = defaultdict(list)
    for p, peps in has.items(): same[frozenset(peps)].append(p)
    return sorted(tuple(sorted(g)) for g in same.values())


def _cover_ok(fn):
    for n, (m,) in enumerate(_maps(), 1):
        got = list(fn({k: set(v) for k, v in m.items()})); want = parsimonious_set(m); chosen = set(got)
        missing = [k for k, v in m.items() if not (v & chosen)]
        if missing: return 0.0, f"Case {n} ({len(m):,} peptides): {len(missing):,} peptides are in none of your {len(chosen):,} proteins, for example {missing[0]}."
        if len(chosen) > len(want): return 0.0, f"Case {n} ({len(m):,} peptides): your {len(chosen):,} proteins explain every peptide, but {len(want):,} are enough."
    return 1.0, "Every peptide is explained in all 4 cases, with no more proteins than the greedy answer."


@P.task(6, "Parsimony: return a list of proteins, as short as you can make it, such that every peptide is contained in at least one of them. Graded by two properties: every peptide is explained, and your list is no longer than the greedy answer.",
        "Greedy set cover: repeatedly take the protein that contains the most peptides not yet explained, until none are left. Keep counts up to date rather than recounting everything each round: the real case has 11,000 peptides.",
        _cover_ok)
def parsimonious_set(peptides):
    has = defaultdict(set)
    for pep, proteins in peptides.items():
        for p in proteins: has[p].add(pep)
    left = {p: set(v) for p, v in has.items()}; chosen = []
    while True:
        best = max(sorted(left), key=lambda p: len(left[p]), default=None)
        if best is None or not left[best]: return chosen
        chosen.append(best); explained = left.pop(best)
        for pep in explained:
            for p in peptides[pep]:
                if p in left: left[p].discard(pep)


def _fdr_cases():
    t = load_peptides(); r = np.random.default_rng(0); razor = np.array([f"P{i}" for i in r.integers(0, 30, 200)]); dec = np.char.startswith(razor, "P2")
    return [(razor, dec, 1), (razor, dec, 5), (t.razor.to_numpy(), t.decoy.to_numpy(), 1), (t.razor.to_numpy(), t.decoy.to_numpy(), 2), (t.razor.to_numpy(), t.decoy.to_numpy(), 3)]


@P.task(4, "`razor[i]` is the protein that peptide i is assigned to and `is_decoy[i]` says whether that peptide is a decoy (all peptides of a decoy protein are decoys). Keep the proteins with at least `min_peptides` peptides. "
           "Return (number of real proteins kept, number of decoy proteins kept, decoys divided by real).",
        "Count peptides per protein (np.unique with return_counts, or a pandas groupby), then count decoy and real proteins among those that pass.",
        cases(lambda *a: protein_error_rate(*a), _fdr_cases, label=lambda a: f"{len(a[0]):,} peptides, at least {a[2]} per protein"))
def protein_error_rate(razor, is_decoy, min_peptides=1):
    t = pd.DataFrame(dict(razor=razor, decoy=is_decoy)).groupby("razor").agg(n=("decoy", "size"), decoy=("decoy", "first")); t = t[t.n >= min_peptides]
    real, decoys = int((~t.decoy).sum()), int(t.decoy.sum()); return real, decoys, decoys / real


def _ratio_cases():
    t = load_peptides(); out = [(np.array([[10.0, 10.2, np.nan], [8.0, 8.0, 8.0]]), np.array([[11.0, 11.4, 11.2], [np.nan, np.nan, 9.5]])), (np.array([[np.nan, np.nan, np.nan]]), np.array([[5.0, 5.0, 5.0]]))]
    for name in ("P02768ups|ALBU_HUMAN_UPS", "sp|P00924|ENO1_YEAST"):
        rows = t[t.razor == name]
        if len(rows): out.append((rows[["A1", "A2", "A3"]].to_numpy(), rows[["B1", "B2", "B3"]].to_numpy()))
    return out


@P.task(4, "One protein, two conditions. `log_a` and `log_b` are peptides × runs arrays of log2 intensities, NaN where a peptide was not measured. For every peptide measured at least once in each condition, take (mean of its runs in B) − (mean of its runs in A). "
           "Return the median of these differences, or NaN if no peptide qualifies.",
        "np.nanmean along the runs (silence the warning for all-NaN rows), then np.nanmedian of the differences.",
        cases(lambda *a: protein_log_ratio(*a), _ratio_cases, same=lambda a, b: (np.isnan(a) and np.isnan(b)) or bool(np.isclose(a, b, atol=1e-9)), label=lambda a: f"{len(a[0])} peptides"))
def protein_log_ratio(log_a, log_b):
    ok = ~np.isnan(log_a).all(1) & ~np.isnan(log_b).all(1)
    if not ok.any(): return float("nan")
    return float(np.median(np.nanmean(log_b[ok], axis=1) - np.nanmean(log_a[ok], axis=1)))
