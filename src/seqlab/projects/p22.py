"""P22: quality control in metabolomics. Masses and adducts, then normalisation, drift and honest statistics on 172 real runs."""
import numpy as np
import pandas as pd
from scipy import stats

from .. import omics
from ..ui import bh
from .core import cases, close, project, threshold

ELECTRON, PROTON = 0.00054858, 1.007276
ADDUCTS = {"[M+H]+": 1.007825 - ELECTRON, "[M+Na]+": 22.989770 - ELECTRON, "[M+K]+": 38.963707 - ELECTRON, "[M+NH4]+": 18.034374 - ELECTRON, "[M-H]-": -(1.007825 - ELECTRON)}

P = project("P22", "Quality control in metabolomics",
            "Twenty heart extracts, ten from cows and ten from sheep, were each measured about seven times over eight batches, with a pooled quality-control (QC) sample injected throughout. "
            "Write the checks and corrections every metabolomics study needs, and then compare the species without fooling yourself.", "22_metabolomics")


@P.task(1, "Return the mass error in parts per million between an observed and a theoretical m/z.", "(observed − theoretical) / theoretical × 1,000,000. Keep the sign.",
        cases(lambda *a: ppm_error(*a), [(180.0639, 180.0634), (500.0, 500.005), (132.07675, 132.07675)]))
def ppm_error(observed, theoretical):
    return (observed - theoretical) / theoretical * 1e6


@P.task(2, "Return the m/z at which a molecule of the given neutral monoisotopic mass appears as one of the singly charged adducts in ADDUCTS (seqlab.projects.p22): "
           "'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+' or '[M-H]-'.",
        "An ion is the molecule plus the adduct atom minus (or plus) one electron. ADDUCTS already holds those shifts.",
        cases(lambda *a: adduct_mz(*a), [(180.06339, "[M+H]+"), (180.06339, "[M+Na]+"), (180.06339, "[M-H]-"), (131.09463, "[M+K]+"), (89.04768, "[M+NH4]+")], same=lambda a, b: abs(a - b) < 2e-5))
def adduct_mz(neutral_mass, adduct):
    return neutral_mass + ADDUCTS[adduct]


@P.task(2, "Natural carbon is about 1.07% carbon-13. Given the intensities of a molecule's monoisotopic peak and of the peak one neutron heavier, estimate its number of carbon atoms (rounded to a whole number).",
        "Each carbon has a 1.07% chance of being heavy, so M+1 / M ≈ carbons × 0.0107 / 0.9893.",
        cases(lambda *a: carbon_count(*a), [(1e6, 6.5e4), (3.2e5, 3.5e3), (1e5, 2.1e4), (5e4, 1.2e4)], same=lambda a, b: int(a) == int(b)))
def carbon_count(m0, m1):
    return int(round(m1 / m0 * 0.9893 / 0.0107))


def _table(seed, n=30, m=12, nan=0.05):
    r = np.random.default_rng(seed); X = pd.DataFrame(np.exp(r.normal(8, 1, (1, m)) + r.normal(0, 0.2, (n, m)) + r.normal(0, 0.4, (n, 1))), columns=[f"f{i}" for i in range(m)])
    return X.mask(r.random(X.shape) < nan)


@P.task(2, "Return the relative standard deviation of every column in percent: 100 × standard deviation / mean, ignoring missing values. Return a pandas Series.",
        "pandas skips NaN by default. Its std uses n − 1, which is what is wanted.", cases(lambda X: rsd(X), lambda: [(_table(0),), (_table(1, 8, 5, 0.2),)], label=lambda a: f"{a[0].shape[0]} samples x {a[0].shape[1]} features"))
def rsd(X):
    return 100 * X.std() / X.mean()


@P.task(3, "Probabilistic quotient normalisation. Divide every sample (row) by the median, over features, of its ratios to the `reference` spectrum (a Series indexed by feature). Ignore missing values.",
        "A diluted sample has every ratio lowered by the same factor, and the median ratio estimates that factor without being fooled by the few features that really differ.",
        cases(lambda X, ref: pqn(X, ref), lambda: [(_table(2), _table(2).median()), (_table(3, 10, 40, 0.1), _table(3, 10, 40, 0.1).iloc[:3].median())],
              same=lambda a, b: np.shape(a) == np.shape(b) and np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-6, equal_nan=True), label=lambda a: f"{a[0].shape[0]} samples x {a[0].shape[1]} features"))
def pqn(X, reference):
    return X.div(X.div(reference, axis=1).median(axis=1), axis=0)


def prepared():
    """The study after PQN against the median QC sample: (intensities, sample table)."""
    X, meta = omics.load_mtbls79(); return pqn(X, X[meta.group == "QC"].median()), meta


def _batch(fn):
    X, meta = prepared(); qc = (meta.group == "QC").to_numpy(); fixed = fn(X.copy(), meta.batch.to_numpy(), qc)
    if not isinstance(fixed, pd.DataFrame) or fixed.shape != X.shape: return 0.0, "Return a DataFrame of the same shape."
    before, after = float(rsd(X[qc]).median()), float(rsd(fixed[qc]).median())
    scale = float((fixed[qc].median() / X[qc].median()).median())
    if not 0.8 < scale < 1.25: return 0.0, f"The overall level of the features changed by a factor of {scale:.2f}. Scale each batch to the level of all QC samples, not to 1."
    return (1.0 if after <= 12 else 0.5 if after <= 16 else 0.0), f"Median QC RSD {before:.1f}% before, {after:.1f}% after (full marks at 12% or less)."


@P.task(4, "Remove batch effects with the QC samples. For every feature and batch, divide all samples of the batch by (median of that batch's QC samples) / (median of all QC samples). "
           "`batch` gives each row's batch and `is_qc` marks the QC rows. Return a DataFrame.",
        "The QC sample is the same material every time, so any change in it between batches is the instrument, not biology. Loop over the batches; each step is one division.", _batch)
def batch_correct(X, batch, is_qc):
    out = X.copy(); overall = X[is_qc].median()
    for b in np.unique(batch):
        rows = batch == b
        out.loc[rows] = X.loc[rows].div(X[rows & is_qc].median() / overall, axis=1)
    return out


def cleaned():
    X, meta = prepared(); qc = (meta.group == "QC").to_numpy(); fixed = batch_correct(X, meta.batch.to_numpy(), qc)
    return fixed.loc[:, rsd(fixed[qc]) < 20], meta


def _species(fn):
    X, meta = cleaned(); bio = (meta.group != "QC").to_numpy(); q = pd.Series(fn(X[bio].copy(), meta[bio].copy()))
    want = species_test(X[bio], meta[bio]); n, n_ref = int((q < 0.05).sum()), int((want < 0.05).sum())
    naive = int((bh(stats.ttest_ind(np.log2(X[bio][(meta.group[bio] == "C")]), np.log2(X[bio][(meta.group[bio] == "S")]), nan_policy="omit").pvalue) < 0.05).sum())
    if len(q) != X.shape[1]: return 0.0, f"Expected one q-value per feature ({X.shape[1]}), got {len(q)}."
    if n > (n_ref + naive) / 2: return 0.0, f"{n} features at q < 0.05. That is close to the {naive} you get by treating all {bio.sum()} runs as independent; with the 20 animals as units it is about {n_ref}."
    agree = float(((q < 0.05) == (want < 0.05)).mean())
    return (1.0 if agree >= 0.95 else 0.5 if agree >= 0.85 else 0.0), f"{n} features at q < 0.05 ({n_ref} in the reference, {naive} with pseudoreplication). Agreement with the reference: {agree:.0%}."


@P.task(4, "Compare cow and sheep. `X` holds the biological runs (rows) and `meta` their 'group' (C or S) and 'animal'. Each animal was measured several times, and those runs are not independent. "
           "Return a Series of Benjamini-Hochberg q-values, one per feature, from a test with the animals as units, on log2 intensities.",
        "Average the log intensities of each animal first (groupby), which leaves 10 against 10. Then an ordinary t-test, and seqlab.ui.bh for the q-values.", _species)
def species_test(X, meta):
    per_animal = np.log2(X).groupby(meta.animal.to_numpy()).mean()
    cow = per_animal.index.str.startswith("C")
    p = stats.ttest_ind(per_animal[cow], per_animal[~cow], nan_policy="omit").pvalue
    return pd.Series(bh(np.asarray(p)), index=X.columns)
