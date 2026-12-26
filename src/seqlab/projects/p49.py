"""P49: virtual screening: ranking a library by similarity or by a model, and measuring what the ranking is worth."""
import warnings

import numpy as np
import pandas as pd

from .. import data
from . import p48
from .core import cases, project, threshold

P = project("P49", "Ranking a compound library",
            "Real high-throughput screens with a handful of actives among fifteen thousand molecules. Rank a library from known actives, measure enrichment at the top of a ranking, "
            "build a model that uses the inactives too, and keep the evaluation honest when the actives come in families.", "49_virtual_screening")

MUV_ASSAYS = ["MUV-466", "MUV-548", "MUV-600", "MUV-644", "MUV-652", "MUV-689", "MUV-692", "MUV-712", "MUV-713", "MUV-733", "MUV-737", "MUV-810", "MUV-832", "MUV-846", "MUV-852", "MUV-858", "MUV-859"]
TOX21_ASSAYS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]


def load_assay(assay="MUV-846"):
    """One screen. Returns a dictionary: `smiles`, `active` (0 or 1), `fingerprints` (molecules × 2048), `scaffold` and `assay`.
    MUV assays (Rohrer and Baumann 2009) are PubChem screens whose decoys were chosen to make the task hard; Tox21 assays are toxicity screens with far more actives. Built once and kept next to the downloads."""
    cache = data.DATA_DIR / "chem" / f"{assay}.npz"
    if not cache.exists():
        table = pd.read_csv(data.fetch("muv_screens" if assay.startswith("MUV") else "tox21_screens")); d = table[table[assay].notna()].reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); keep = [i for i, s in enumerate(d.smiles) if p48.molecule(s) is not None]
        smiles = [d.smiles[i] for i in keep]
        np.savez_compressed(cache, smiles=np.array(smiles), active=d[assay].to_numpy()[keep].astype(np.int8), fingerprints=p48.fingerprints(smiles), scaffold=p48.scaffolds(smiles))
    z = np.load(cache, allow_pickle=False); return dict(smiles=z["smiles"].astype(str), active=z["active"].astype(int), fingerprints=z["fingerprints"], scaffold=z["scaffold"].astype(str), assay=assay)


def forest(F_train, y_train, F_test, trees=300, seed=0):
    """A random forest on fingerprints, weighted to compensate for the rarity of actives. Returns the predicted probability of being active for the test molecules."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(trees, n_jobs=2, random_state=seed, class_weight="balanced_subsample").fit(F_train, y_train).predict_proba(F_test)[:, 1]


def model_scores(assay="MUV-846", folds=5, seed=0):
    """Cross-validated predictions for a whole assay: every molecule scored by a forest fitted on the other folds. Computed once and kept next to the downloads."""
    from sklearn.model_selection import StratifiedKFold
    cache = data.DATA_DIR / "chem" / f"{assay}_cv{folds}_{seed}.npy"
    if not cache.exists():
        d = load_assay(assay); F, y = d["fingerprints"], d["active"]; out = np.zeros(len(y))
        for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(F, y): out[test] = forest(F[train], y[train], F[test], seed=seed)
        np.save(cache, out)
    return np.load(cache)


def similarity_runs(assay="MUV-846", n_queries=5, repeats=20):
    """Enrichment and related measures from `repeats` different query sets of `n_queries` known actives. Returns a table. Computed once and kept."""
    cache = data.DATA_DIR / "chem" / f"{assay}_sim{n_queries}_{repeats}.csv"
    if not cache.exists():
        d = load_assay(assay); F, y, sc = d["fingerprints"], d["active"], d["scaffold"]; acts = np.flatnonzero(y == 1); rows = []
        for k in range(repeats):
            q = np.random.default_rng(k).choice(acts, n_queries, replace=False); rest = np.setdiff1d(np.arange(len(y)), q); s = similarity_search(F[rest], F[q])
            rows.append(dict(ef_01=enrichment(s, y[rest], 0.001), ef_1=enrichment(s, y[rest], 0.01), ef_5=enrichment(s, y[rest], 0.05), bedroc=bedroc(s, y[rest], 20.0), scaffolds=scaffold_hits(s, y[rest], sc[rest], 0.01)[0]))
        pd.DataFrame(rows).to_csv(cache, index=False)
    return pd.read_csv(cache)


def _scores(seed, n=2000, rate=0.01, lift=1.2):
    r = np.random.default_rng(seed); y = (r.random(n) < rate).astype(int); return np.round(r.normal(y * lift, 1), 3), y


@P.task(3, "Enrichment at the top of a ranking. Rank the molecules by `score`, highest first, and take the top `fraction` of the library (at least one molecule, rounded to the nearest whole number). "
           "Return the share of actives in that slice divided by the share of actives in the whole library: how many times better than picking at random.",
        "k = max(1, round(fraction * len(y))); top = np.argsort(-score, kind='stable')[:k]; y[top].mean() / y.mean().",
        cases(lambda s, y, f: enrichment(s, y, f), lambda: [(*_scores(0), 0.01), (*_scores(1, 5000, 0.004, 2.0), 0.05), (*_scores(2), 1.0), (np.array([5.0, 4, 3, 2, 1]), np.array([1, 0, 0, 0, 1]), 0.2)], label=lambda a: f"{len(a[0])} molecules, top {a[2]:.0%}"))
def enrichment(score, active, fraction=0.01):
    active = np.asarray(active, float); k = max(1, int(round(fraction * len(active))))
    return float(active[np.argsort(-np.asarray(score), kind="stable")[:k]].mean() / active.mean())


@P.task(3, "The ranking a chemist would start from: score every molecule by its **largest** Tanimoto similarity to any of the query molecules. `F` is the library's fingerprints and `queries` the fingerprints of the known actives. "
           "Return one score per library molecule.",
        "p48.tanimoto(F, queries) gives a library × queries matrix; take the maximum along axis 1.",
        cases(lambda F, q: similarity_search(F, q), lambda: [(lambda r: (r.integers(0, 2, (60, 128)).astype(np.uint8), r.integers(0, 2, (4, 128)).astype(np.uint8)))(np.random.default_rng(0)), (lambda r: (r.integers(0, 2, (30, 64)).astype(np.uint8), r.integers(0, 2, (1, 64)).astype(np.uint8)))(np.random.default_rng(1))], label=lambda a: f"{len(a[0])} molecules, {len(a[1])} queries"))
def similarity_search(F, queries):
    return p48.tanimoto(np.asarray(F), np.asarray(queries)).max(1)


def _ranked(seed, n=3000, rate=0.01):
    r = np.random.default_rng(seed); y = (r.random(n) < rate).astype(int); return np.round(r.normal(y, 1), 3), y


@P.task(4, "The hit curve. For every number of molecules screened from the top of the ranking, from 0 to all of them, return the number of actives found by then: an array of length len(score) + 1 starting at 0.",
        "order = np.argsort(-score, kind='stable'); np.r_[0, np.cumsum(active[order])].",
        cases(lambda s, y: hit_curve(s, y), lambda: [_ranked(0), _ranked(1, 500, 0.05), (np.array([3.0, 1, 2]), np.array([0, 1, 1]))], label=lambda a: f"{len(a[0])} molecules"))
def hit_curve(score, active):
    return np.r_[0, np.cumsum(np.asarray(active)[np.argsort(-np.asarray(score), kind="stable")])]


@P.task(3, "The Boltzmann-enhanced discrimination of ROC (BEDROC) in its simplest useful form: a weighted count of where the actives sit. With ranks r₁ … r_m of the actives (1 = best) among n molecules, "
           "return (Σ exp(−alpha·rᵢ/n)) / m, divided by the value the same sum would have if the actives were spread evenly, that is by (1 − exp(−alpha))/(alpha·m/n) ÷ (m/n) = (1 − exp(−alpha))/alpha. "
           "A value of 1 means no better than chance; larger means actives concentrated at the top.",
        "ranks = np.argsort(np.argsort(-score, kind='stable'), kind='stable') + 1 gives each molecule's rank; take ranks[active == 1].",
        cases(lambda s, y, a: bedroc(s, y, a), lambda: [(*_ranked(0), 20.0), (*_ranked(1, 500, 0.05), 20.0), (*_ranked(2), 100.0), (np.array([3.0, 2, 1]), np.array([1, 0, 0]), 10.0)], label=lambda a: f"{len(a[0])} molecules, alpha = {a[2]}"))
def bedroc(score, active, alpha=20.0):
    active = np.asarray(active); n = len(active); ranks = np.argsort(np.argsort(-np.asarray(score), kind="stable"), kind="stable") + 1
    return float(np.exp(-alpha * ranks[active == 1] / n).mean() / ((1 - np.exp(-alpha)) / alpha))


def _groups(seed, n=400, k=60): r = np.random.default_rng(seed); return r.integers(0, k, n).astype(str), (r.random(n) < 0.08).astype(int)


@P.task(4, "Honest counting when actives come in families. `scaffold` gives each molecule's scaffold. Return the number of **distinct scaffolds** among the actives found in the top `fraction` of the ranking, "
           "and the number among all actives, as a pair. Finding ten analogues of one compound is one discovery, not ten.",
        "Take the same top slice as in your enrichment function, keep the actives in it, and count distinct scaffolds with len(set(...)).",
        cases(lambda s, y, sc, f: scaffold_hits(s, y, sc, f), lambda: [(lambda sc, y: (np.random.default_rng(9).random(len(y)), y, sc, 0.05))(*_groups(0, 2000)), (lambda sc, y: (np.random.default_rng(3).random(400), y, sc, 0.1))(*_groups(1)),
            (np.array([4.0, 3, 2, 1]), np.array([1, 1, 0, 1]), np.array(["a", "a", "b", "c"]), 0.5)], label=lambda a: f"{len(a[0])} molecules, top {a[3]:.0%}"))
def scaffold_hits(score, active, scaffold, fraction=0.01):
    active, scaffold = np.asarray(active), np.asarray(scaffold); k = max(1, int(round(fraction * len(active)))); top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return len(set(scaffold[top][active[top] == 1])), len(set(scaffold[active == 1]))


def _library(seed=0):
    d = load_assay("MUV-846"); r = np.random.default_rng(seed); keep = np.r_[np.flatnonzero(d["active"] == 1), r.choice(np.flatnonzero(d["active"] == 0), 3000, replace=False)]
    return d["fingerprints"][keep], d["active"][keep], d["scaffold"][keep]


def _ranking_quality(fn):
    F, y, sc = _library(); r = np.random.default_rng(1); out = []
    for seed in range(6):
        q = np.random.default_rng(seed).choice(np.flatnonzero(y == 1), 5, replace=False); rest = np.setdiff1d(np.arange(len(y)), q); s = np.asarray(fn(F[rest], F[q], y[rest]))
        if s.shape != (len(rest),): return 0.0
        out.append(enrichment(s, y[rest], 0.01))
    return float(np.mean(out))


@P.task(6, "Put it together: a scoring function for a real screen. Given the library's fingerprints `F`, the fingerprints `queries` of five known actives, and `labels` (0 or 1) for the library molecules **excluding** the queries, "
           "return one score per library molecule. You may use similarity to the queries, a model trained on `labels` (the inactives are informative), or both. Graded on the mean enrichment in the top 1% over six choices of query, "
           "on a real assay with 30 actives among 3,030 molecules; a similarity search alone scores about 17 and random order about 3.",
        "p49.forest(F, labels, F) would be circular. Train on part and predict the rest, or combine a model trained on the labelled molecules with the similarity score.",
        threshold(_ranking_quality, 30.0, 18.0, text="mean enrichment at 1% of {:.1f}", better="higher"))
def rank_library(F, queries, labels):
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(F))
    for train, test in StratifiedKFold(3, shuffle=True, random_state=0).split(F, labels): out[test] = forest(F[train], labels[train], F[test])
    return out + 0.3 * similarity_search(F, queries)
