"""P45: evaluating a diagnostic test and a risk model: thresholds, ROC curves, predictive values, calibration and net benefit."""
import warnings

import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P45", "Is this test any good?",
            "Two blood biomarkers in 113 patients, and a diabetes risk model developed in 200 women and checked in 332 others. Turn a marker and a threshold into sensitivity and specificity, trace the ROC curve, "
            "convert to predictive values at a given prevalence, check calibration, adjust a model to a new prevalence and compute its net benefit.", "45_diagnostic_tests")

PIMA = ["npreg", "glu", "bp", "skin", "bmi", "ped", "age"]


def load_asah():
    """Patients after aneurysmal subarachnoid haemorrhage (Turck et al. 2010). A table with `poor` (1 = poor outcome at six months), the blood markers `s100b` and `ndka`, the clinical grade `wfns` (1 to 5), `age` and `gender`."""
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); a = rdata.read_rda(str(data.fetch("asah_biomarkers")))["aSAH"]
    return pd.DataFrame(dict(poor=(a.outcome.astype(str) == "Poor").astype(int).to_numpy(), s100b=a.s100b.to_numpy(float), ndka=a.ndka.to_numpy(float), wfns=a.wfns.astype(str).astype(int).to_numpy(), age=a.age.to_numpy(float), gender=a.gender.astype(str).to_numpy()))


def load_pima():
    """Diabetes in Pima women (Smith et al. 1988), as split in the MASS package. Returns (development, validation) tables with `diabetes` (0 or 1) and seven measurements: pregnancies, plasma glucose after a glucose load,
    diastolic blood pressure, skin fold, body mass index, a family-history score and age."""
    def read(name): d = pd.read_csv(data.fetch(name)); return d[PIMA].assign(diabetes=(d.type == "Yes").astype(int))
    return read("pima_train"), read("pima_test")


def logistic(X, y):
    """Fit a logistic regression by maximum likelihood (Newton's method) with an intercept. Returns the coefficients, intercept first."""
    X = np.c_[np.ones(len(X)), np.asarray(X, float)]; beta = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta)); step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-10 * np.eye(len(beta)), X.T @ (np.asarray(y) - p)); beta += step
        if np.abs(step).max() < 1e-10: break
    return beta


def predict(beta, X):
    """Predicted probabilities from `logistic` coefficients."""
    return 1 / (1 + np.exp(-(beta[0] + np.asarray(X, float) @ beta[1:])))


def _marker(seed, n=120, shift=1.0, digits=1): r = np.random.default_rng(seed); y = (r.random(n) < 0.35).astype(int); return np.round(r.normal(y * shift, 1), digits), y


@P.task(2, "A test is called positive when `marker >= threshold`. `disease` is 0 or 1. Return (sensitivity, specificity): the share of diseased people who test positive, and the share of healthy people who test negative.",
        "positive = marker >= threshold; two means over boolean masks.", cases(lambda m, d, t: sens_spec(m, d, t), lambda: [(*_marker(0), 0.5), (*_marker(1), -9.0), (*_marker(2), 9.0), (np.array([1.0, 2, 3, 4]), np.array([0, 0, 1, 1]), 3.0)], label=lambda a: f"{len(a[0])} people, threshold {a[2]}"))
def sens_spec(marker, disease, threshold):
    positive = np.asarray(marker) >= threshold; disease = np.asarray(disease).astype(bool)
    return float(positive[disease].mean()), float((~positive[~disease]).mean())


@P.task(4, "The ROC curve. Use every distinct value of `marker` as a threshold, from the largest down. Return (fpr, tpr, auc): the false-positive rate (1 − specificity) and true-positive rate (sensitivity) at each threshold, "
           "with the point (0, 0) in front, and the area under the curve by the trapezoid rule.",
        "thresholds = np.unique(marker)[::-1]; build the two lists with your sens_spec, put 0 in front of each; np.trapezoid(tpr, fpr).",
        cases(lambda m, d: roc(m, d), lambda: [_marker(0), _marker(1, 300, 0.3, 0), (np.array([1.0, 2, 3, 4]), np.array([0, 1, 0, 1])), (np.array([5.0, 5, 5, 5]), np.array([0, 1, 0, 1]))], label=lambda a: f"{len(a[0])} people, {len(np.unique(a[0]))} distinct values"))
def roc(marker, disease):
    pairs = [sens_spec(marker, disease, t) for t in np.unique(marker)[::-1]]; tpr = np.r_[0.0, [p[0] for p in pairs]]; fpr = np.r_[0.0, [1 - p[1] for p in pairs]]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


@P.task(2, "Predictive values from Bayes' rule. Given sensitivity, specificity and the prevalence of the disease among those tested, return (PPV, NPV): the probability of disease after a positive test, and of no disease after a negative test.",
        "PPV = sens·prev / (sens·prev + (1 − spec)(1 − prev)); NPV by the mirror-image formula.", cases(lambda s, c, p: predictive_values(s, c, p), [(0.9, 0.9, 0.5), (0.9, 0.9, 0.01), (0.63, 0.81, 0.36), (0.99, 0.5, 0.2)], label=lambda a: f"sens {a[0]}, spec {a[1]}, prevalence {a[2]}"))
def predictive_values(sensitivity, specificity, prevalence):
    tp, fp = sensitivity * prevalence, (1 - specificity) * (1 - prevalence); tn, fn = specificity * (1 - prevalence), (1 - sensitivity) * prevalence
    return float(tp / (tp + fp)), float(tn / (tn + fn))


def _risk(seed, n=400, slope=1.0): r = np.random.default_rng(seed); lp = r.normal(-1, 1.5, n); return 1 / (1 + np.exp(-lp)), (r.random(n) < 1 / (1 + np.exp(-slope * lp))).astype(int)


@P.task(3, "A calibration table. Sort the people by predicted probability `p`, cut them into `bins` groups of (nearly) equal size with np.array_split, and return (mean predicted probability, observed share with the outcome) per group, as two arrays.",
        "order = np.argsort(p, kind='stable'); for part in np.array_split(order, bins): p[part].mean(), y[part].mean().", cases(lambda p, y, b: calibration(p, y, b), lambda: [(*_risk(0), 10), (*_risk(1, 95, 0.4), 4), (np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 1, 1]), 2)], label=lambda a: f"{len(a[0])} people, {a[2]} groups"))
def calibration(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float); parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return np.array([p[i].mean() for i in parts]), np.array([y[i].mean() for i in parts])


@P.task(3, "Moving a model to a population with a different prevalence. If a model was developed where the prevalence was `old` and is used where it is `new`, and the test behaves the same in sick and healthy people, each predicted probability changes on the odds scale: "
           "odds_new = odds × [new / (1 − new)] / [old / (1 − old)]. Return the adjusted probabilities.",
        "odds = p / (1 − p); multiply; back with odds / (1 + odds).", cases(lambda p, a, b: shift_prevalence(p, a, b), lambda: [(_risk(0)[0], 0.33, 0.05), (np.array([0.5, 0.9, 0.1]), 0.5, 0.5), (np.array([0.5, 0.2]), 0.5, 0.1)], label=lambda a: f"prevalence {a[1]} → {a[2]}"))
def shift_prevalence(p, old, new):
    odds = np.asarray(p, float) / (1 - np.asarray(p, float)) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)


@P.task(3, "Net benefit. People with predicted probability `p >= threshold` are treated. A true positive counts +1; a false positive costs threshold / (1 − threshold) (the odds at which one is indifferent between treating and not). "
           "Return (true positives − false positives × threshold/(1 − threshold)) / number of people.",
        "treated = p >= threshold; count treated & (y == 1) and treated & (y == 0).", cases(lambda p, y, t: net_benefit(p, y, t), lambda: [(*_risk(0), 0.2), (*_risk(1), 0.5), (np.ones(6), np.array([1, 0, 0, 1, 0, 0]), 0.25), (np.zeros(4), np.array([1, 0, 1, 0]), 0.3)], label=lambda a: f"{len(a[0])} people, threshold {a[2]}"))
def net_benefit(p, y, threshold):
    treated = np.asarray(p) >= threshold; y = np.asarray(y)
    return float(((treated & (y == 1)).sum() - (treated & (y == 0)).sum() * threshold / (1 - threshold)) / len(y))
