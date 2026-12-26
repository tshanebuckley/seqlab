"""P45: time-to-event analysis with gene expression: Kaplan-Meier, the log-rank test, Cox regression and honest evaluation."""
import io

import numpy as np
import pandas as pd
from scipy import stats

from .. import data
from .core import cases, project

P = project("P45", "Survival analysis with omics predictors",
            "198 women with breast cancer followed for up to 25 years, with clinical variables and 76 genes. Estimate survival under censoring, compare groups, write the likelihood behind Cox regression, "
            "and measure how well a risk score orders patients.", "45_survival_analysis")


def load_breast():
    """The TRANSBIG validation series (Desmedt et al. 2007). Returns (clinical, genes): `clinical` has `years` (follow-up), `event` (1 = distant metastasis seen, 0 = censored), `age`, `size` (cm),
    `grade3` (1 = poorly differentiated) and `er_positive`; `genes` is patients × 76 probe sets (log2 expression)."""
    text = data.fetch("breast_survival").read_text(); head, body = text.split("@data"); names = [line.split()[1] for line in head.splitlines() if line.lower().startswith("@attribute")]
    d = pd.read_csv(io.StringIO(body), header=None, names=names, quotechar="'")
    clinical = pd.DataFrame(dict(years=d["t.tdm"] / 365.25, event=d["e.tdm"].astype(int), age=d.age.astype(float), size=d["size"].astype(float), grade3=(d.grade == "poorly differentiated").astype(int), er_positive=(d.er == "positive").astype(int)))
    return clinical, d.iloc[:, 6:].rename(columns=lambda c: c.lstrip("X"))


def cox_fit(X, time, event, ridge=0.0, iterations=100):
    """Cox regression by Newton's method with step halving (Breslow's handling of ties) and an optional ridge penalty ridge/2·|β|². Returns (coefficients, standard errors); NaN where the fit does not converge."""
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X; time, event = np.asarray(time, float), np.asarray(event, float); order = np.argsort(-time, kind="stable"); X, t, e = X[order], time[order], event[order]
    last = np.searchsorted(-t, -t, side="right") - 1; beta = np.zeros(X.shape[1])
    def parts(b):
        eta = X @ b
        if np.abs(eta).max() > 500: return -np.inf, None, None
        w = np.exp(eta); s0 = np.cumsum(w)[last]; s1 = np.cumsum(w[:, None] * X, 0)[last] / s0[:, None]; s2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], 0)[last] / s0[:, None, None]
        return (e * (eta - np.log(s0))).sum() - ridge / 2 * b @ b, (e[:, None] * (X - s1)).sum(0) - ridge * b, (e[:, None, None] * (s2 - s1[:, :, None] * s1[:, None, :])).sum(0) + ridge * np.eye(len(b))
    value, gradient, hessian = parts(beta)
    for _ in range(iterations):
        try: step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError: return np.full(len(beta), np.nan), np.full(len(beta), np.nan)
        scale = 1.0
        while scale > 1e-6:
            new = parts(beta + scale * step)
            if new[0] >= value - 1e-12: break
            scale /= 2
        if scale <= 1e-6: break
        beta = beta + scale * step; moved = np.abs(scale * step).max(); value, gradient, hessian = new
        if moved < 1e-8: break
    if not np.isfinite(value) or np.abs(beta).max() > 50 or np.abs(gradient).max() > 1e-4: return np.full(len(beta), np.nan), np.full(len(beta), np.nan)
    return beta, np.sqrt(np.diag(np.linalg.inv(hessian)))


def cross_validated_risk(X, time, event, ridge, folds=5, seed=0):
    """A risk score for every patient from a model that never saw that patient: columns are standardised and the Cox model fitted on the other folds."""
    X = np.asarray(X, float); fold = np.random.default_rng(seed).permutation(len(time)) % folds; risk = np.zeros(len(time))
    for k in range(folds):
        train = fold != k; mean, sd = X[train].mean(0), X[train].std(0) + 1e-12; beta, _ = cox_fit((X[train] - mean) / sd, time[train], event[train], ridge); risk[~train] = (X[~train] - mean) / sd @ beta
    return risk


def _followup(seed, n=60, ties=False):
    r = np.random.default_rng(seed); x = r.normal(0, 1, n); t = r.exponential(np.exp(-0.7 * x)); c = r.exponential(1.5, n); time = np.minimum(t, c); event = (t <= c).astype(int)
    return (np.ceil(time * 4) / 4 if ties else time), event, x


@P.task(4, "The Kaplan-Meier estimate. `time` is each patient's follow-up and `event` is 1 if the event was seen at that time, 0 if the patient was censored. Return (times, survival): the distinct times at which events happened, in increasing order, "
           "and the estimated share still event-free just after each: the running product of (1 − d/n), with d the events at that time and n the patients still under observation just before it (follow-up ≥ that time).",
        "times = np.unique(time[event == 1]); for each, d = ((time == t) & (event == 1)).sum() and n = (time >= t).sum(); np.cumprod(1 − d/n).",
        cases(lambda t, e: kaplan_meier(t, e), lambda: [_followup(0)[:2], _followup(1, 200, True)[:2], (np.array([1.0, 2, 2, 3, 4]), np.array([1, 0, 1, 1, 0])), (lambda c: (c.years.to_numpy(), c.event.to_numpy()))(load_breast()[0])], label=lambda a: f"{len(a[0])} patients, {int(np.sum(a[1]))} events"))
def kaplan_meier(time, event):
    time, event = np.asarray(time, float), np.asarray(event); times = np.unique(time[event == 1])
    d = np.array([((time == t) & (event == 1)).sum() for t in times]); n = np.array([(time >= t).sum() for t in times])
    return times, np.cumprod(1 - d / n)


@P.task(4, "The log-rank test for two groups (`group` is 0 or 1). At every distinct event time, with n patients at risk (n₁ of them in group 1) and d events, group 1 is expected to have d·n₁/n events, with variance d·(n₁/n)·(1 − n₁/n)·(n − d)/(n − 1) (0 when n = 1). "
           "Sum observed − expected and the variances over the event times; return (chi-square, p) with chi-square = (O − E)² / V and one degree of freedom.",
        "Loop over np.unique(time[event == 1]); at_risk = time >= t. p = stats.chi2.sf(chi, 1).",
        cases(lambda t, e, g: logrank(t, e, g), lambda: [(lambda t, e, x: (t, e, (x > 0).astype(int)))(*_followup(0)), (lambda t, e, x: (t, e, (x > 0.5).astype(int)))(*_followup(1, 200, True)), (lambda c: (c.years.to_numpy(), c.event.to_numpy(), c.er_positive.to_numpy()))(load_breast()[0])], label=lambda a: f"{len(a[0])} patients, {int(np.sum(a[2]))} in group 1"))
def logrank(time, event, group):
    time, event, group = np.asarray(time, float), np.asarray(event), np.asarray(group); diff = var = 0.0
    for t in np.unique(time[event == 1]):
        at_risk = time >= t; n = at_risk.sum(); n1 = (at_risk & (group == 1)).sum(); here = (time == t) & (event == 1); d = here.sum()
        diff += (here & (group == 1)).sum() - d * n1 / n; var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1) if n > 1 else 0.0
    chi = diff ** 2 / var
    return float(chi), float(stats.chi2.sf(chi, 1))


def _cox_cases():
    out = []
    for seed, ties in ((0, False), (1, True)): t, e, x = _followup(seed, 80, ties); X = np.c_[x, np.random.default_rng(seed).normal(0, 1, 80)]; out += [(np.array([0.5, -0.2]), X, t, e), (np.zeros(2), X, t, e)]
    c, g = load_breast(); out.append((np.array([0.3, -0.7]), c[["size", "er_positive"]].to_numpy(float), c.years.to_numpy(), c.event.to_numpy())); return out


@P.task(5, "The Cox partial log-likelihood (Breslow's form for tied times). With η = Xβ, return the sum over patients with an event of η_i − log(Σ exp(η_j)), the inner sum running over all patients still at risk at that patient's time (follow-up ≥ time_i).",
        "For each i with event == 1: risk = time >= time[i]; add eta[i] − log(exp(eta[risk]).sum()). A double loop is fine at this size.",
        cases(lambda b, X, t, e: partial_log_likelihood(b, X, t, e), _cox_cases, label=lambda a: f"{len(a[2])} patients, β = {np.round(a[0], 2).tolist()}"))
def partial_log_likelihood(beta, X, time, event):
    eta = np.asarray(X, float) @ np.asarray(beta, float); time = np.asarray(time, float)
    return float(sum(eta[i] - np.log(np.exp(eta[time >= time[i]]).sum()) for i in np.flatnonzero(event)))


@P.task(4, "Harrell's concordance index. Take every pair of patients in which the one with the shorter follow-up had the event (so the order of the two event times is known; skip pairs with equal times). "
           "Return the share of those pairs in which the patient with the earlier event has the higher `risk`, counting ties in risk as half.",
        "For each i with event == 1: later = time > time[i]; add (risk[i] > risk[later]).sum() + 0.5·(risk[i] == risk[later]).sum(); divide by the number of pairs.",
        cases(lambda r, t, e: concordance(r, t, e), lambda: [(lambda t, e, x: (x, t, e))(*_followup(0)), (lambda t, e, x: (-x, t, e))(*_followup(1, 150, True)), (lambda t, e, x: (np.round(x), t, e))(*_followup(2)), (np.array([3.0, 2, 1]), np.array([1.0, 2, 3]), np.array([1, 1, 0]))], label=lambda a: f"{len(a[1])} patients"))
def concordance(risk, time, event):
    risk, time = np.asarray(risk, float), np.asarray(time, float); pairs = 0; good = 0.0
    for i in np.flatnonzero(event):
        later = time > time[i]; pairs += later.sum(); good += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return float(good / pairs)


@P.task(3, "The cut-point search. `x` is a continuous marker and `cuts` a list of thresholds. For each threshold split the patients into x > threshold and the rest, run your log-rank test, and return the smallest p-value found.",
        "min(logrank(time, event, (x > c).astype(int))[1] for c in cuts).",
        cases(lambda x, t, e, c: smallest_p(x, t, e, c), lambda: [(lambda t, e, x: (x, t, e, np.quantile(x, [0.3, 0.5, 0.7])))(*_followup(0)), (lambda t, e, x: (np.random.default_rng(5).normal(0, 1, len(t)), t, e, np.linspace(-0.8, 0.8, 9)))(*_followup(1, 150))], label=lambda a: f"{len(a[3])} thresholds"))
def smallest_p(x, time, event, cuts):
    return float(min(logrank(time, event, (np.asarray(x) > c).astype(int))[1] for c in cuts))
