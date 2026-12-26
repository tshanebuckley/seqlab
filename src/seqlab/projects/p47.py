"""P47: a randomised trial and its subgroups: effect measures, balance, interaction tests and multiplicity."""
import numpy as np
import pandas as pd
from scipy import stats

from .. import data
from .core import cases, project

P = project("P47", "Reading a randomised trial",
            "602 patients randomised to indomethacin or placebo before a procedure that can cause pancreatitis. Estimate the effect on the absolute and the relative scale, check that randomisation balanced the groups, "
            "test whether the effect differs between subgroups, and correct a family of p-values.", "47_trials_and_subgroups")

NAMES = {"gender": "Male", "sod": "Sphincter of Oddi dysfunction", "pep": "Previous pancreatitis after ERCP", "recpanc": "Recurrent pancreatitis", "psphinc": "Pancreatic sphincterotomy", "difcan": "Difficult cannulation",
         "paninj": "Contrast injected into pancreas", "prophystent": "Prophylactic stent", "therastent": "Therapeutic stent", "pdstent": "Pancreatic duct stent", "sodsom": "Manometry done", "bsphinc": "Biliary sphincterotomy", "train": "Trainee involved"}


def load_trial():
    """The indomethacin trial (Elmunzer et al. 2012). Returns (treated, pancreatitis, subgroups): two 0/1 arrays over the 602 patients, and a table of 0/1 baseline characteristics (one column per subgroup;
    only characteristics with at least 40 patients on each side are kept, plus age over 45, a high risk score and the largest centre)."""
    d = pd.read_csv(data.fetch("indo_rct")); treated = (d.rx == "1_indomethacin").to_numpy().astype(int); outcome = (d.outcome == "1_yes").to_numpy().astype(int)
    groups = {label: (d[c] == sorted(d[c].unique())[1]).to_numpy().astype(int) for c, label in NAMES.items()} | {"Older than 45": (d.age > 45).to_numpy().astype(int), "Risk score 3 or more": (d.risk >= 3).to_numpy().astype(int), "Largest centre": (d.site == "2_IU").to_numpy().astype(int)}
    return treated, outcome, pd.DataFrame({k: v for k, v in groups.items() if min(v.sum(), len(v) - v.sum()) >= 40})


def _trial(seed, n=300, effect=-0.08, base=0.2): r = np.random.default_rng(seed); t = r.integers(0, 2, n); return t, (r.random(n) < base + effect * t).astype(int)


@P.task(3, "`treated` and `outcome` are 0/1 arrays. Return (difference, standard error): the risk of the outcome in the treated minus the risk in the controls, and its standard error √(p₁(1 − p₁)/n₁ + p₀(1 − p₀)/n₀).",
        "p1 = outcome[treated == 1].mean() and so on.", cases(lambda t, y: risk_difference(t, y), lambda: [_trial(0), _trial(1, 80, 0.1), (np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 1, 1, 0, 0]))], label=lambda a: f"{len(a[0])} patients"))
def risk_difference(treated, outcome):
    treated, outcome = np.asarray(treated), np.asarray(outcome, float); a, b = outcome[treated == 1], outcome[treated == 0]
    return float(a.mean() - b.mean()), float(np.sqrt(a.mean() * (1 - a.mean()) / len(a) + b.mean() * (1 - b.mean()) / len(b)))


@P.task(3, "The relative risk with its 95% interval. Return (rr, low, high): the risk in the treated divided by the risk in the controls, and the interval exp(log rr ± 1.96·se) with se = √(1/a − 1/n₁ + 1/c − 1/n₀), "
           "where a and c are the numbers of events in the treated and control groups.",
        "Work on the log scale and exponentiate at the end.", cases(lambda t, y: relative_risk(t, y), lambda: [_trial(0), _trial(1, 2000, -0.05), (np.array([1] * 10 + [0] * 10), np.array([1, 1] + [0] * 8 + [1, 1, 1, 1] + [0] * 6))], label=lambda a: f"{len(a[0])} patients"))
def relative_risk(treated, outcome):
    treated, outcome = np.asarray(treated), np.asarray(outcome); a, n1 = outcome[treated == 1].sum(), (treated == 1).sum(); c, n0 = outcome[treated == 0].sum(), (treated == 0).sum()
    rr = (a / n1) / (c / n0); se = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    return float(rr), float(np.exp(np.log(rr) - 1.96 * se)), float(np.exp(np.log(rr) + 1.96 * se))


@P.task(2, "Balance after randomisation. For a 0/1 baseline characteristic `x`, return the standardised difference between the arms: (share with x among the treated − share among the controls) / √(p(1 − p)), with p the share over all patients.",
        "Three means.", cases(lambda t, x: standardised_difference(t, x), lambda: [_trial(0), _trial(3, 50, 0.0, 0.5), (np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]))], label=lambda a: f"{len(a[0])} patients"))
def standardised_difference(treated, x):
    treated, x = np.asarray(treated), np.asarray(x, float); p = x.mean()
    return float((x[treated == 1].mean() - x[treated == 0].mean()) / np.sqrt(p * (1 - p)))


def _sub(seed, n=400): r = np.random.default_rng(seed + 50); t, y = _trial(seed, n); return t, y, r.integers(0, 2, n)


@P.task(4, "The interaction test. `group` is a 0/1 subgroup indicator. Compute the risk difference and its standard error within group 1 and within group 0 (with your first function), and return (z, p): "
           "z = (difference₁ − difference₀) / √(se₁² + se₀²) and the two-sided p-value from the normal distribution. This asks whether the effect **differs** between the subgroups.",
        "p = 2 * stats.norm.sf(abs(z)).", cases(lambda t, y, g: interaction(t, y, g), lambda: [_sub(0), _sub(1, 1500), _sub(2, 120)], label=lambda a: f"{len(a[0])} patients, {int(a[2].sum())} in the subgroup"))
def interaction(treated, outcome, group):
    treated, outcome, group = np.asarray(treated), np.asarray(outcome), np.asarray(group); d1, s1 = risk_difference(treated[group == 1], outcome[group == 1]); d0, s0 = risk_difference(treated[group == 0], outcome[group == 0])
    z = (d1 - d0) / np.hypot(s1, s0)
    return float(z), float(2 * stats.norm.sf(abs(z)))


@P.task(4, "Holm's correction for a family of tests. Sort the m p-values in increasing order; multiply the smallest by m, the next by m − 1, and so on; make the result non-decreasing (each value at least as large as the one before) and cap it at 1. "
           "Return the adjusted p-values in the **original** order.",
        "order = np.argsort(p); adj = np.maximum.accumulate(p[order] * (m − np.arange(m))); out[order] = np.minimum(adj, 1).",
        cases(lambda p: holm(p), lambda: [(np.array([0.01, 0.04, 0.03, 0.2]),), (np.random.default_rng(0).random(16) ** 2,), (np.array([0.5]),), (np.array([0.001, 0.001, 0.9]),)], label=lambda a: f"{len(a[0])} tests"))
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p, kind="stable"); out = np.empty(m); out[order] = np.minimum(np.maximum.accumulate(p[order] * (m - np.arange(m))), 1.0)
    return out
