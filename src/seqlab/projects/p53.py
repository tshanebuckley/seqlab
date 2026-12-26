"""P53: causal inference from observational data: propensity scores, weighting, a within-person design, a negative control and a sensitivity bound."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, close, project

P = project("P53", "Does an exposure cause the outcome?",
            "1,595 stool samples from 130 people in the HMP2 cohort, 158 of them taken while the person was on antibiotics. "
            "Estimate the effect of antibiotics on gut dysbiosis four ways, and use a negative control to measure how much confounding each one leaves behind.",
            "53_causal_inference")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def load_cohort():
    """One row per stool sample, with the exposure, the outcome, the measured confounders and the person it came from, ordered in time within each person."""
    taxa = pd.read_csv(data.fetch("hmp2_taxonomy"), sep=None, engine="python", index_col=0)
    meta = pd.read_csv(data.fetch("hmp2_metadata"), sep=None, engine="python")
    share = taxa.to_numpy(float); share = share / share.sum(1, keepdims=True)
    out = meta.assign(shannon=shannon(share), richness=(share > 1e-5).sum(1),
                      antibiotic=(meta.antibiotics == "Yes").astype(int),
                      dysbiosis=(meta.dysbiosis_binary == "Yes").astype(int))
    out = out.sort_values(["subject", "collection"]).reset_index(drop=True)
    out["previous_dysbiosis"] = out.groupby("subject").dysbiosis.shift(1)
    out["previous_antibiotic"] = out.groupby("subject").antibiotic.shift(1)
    return out


def confounders(cohort):
    """The measured confounders as a numeric matrix: diagnosis and clinical centre as indicators, plus age."""
    X = pd.get_dummies(cohort[["diagnosis", "site"]], drop_first=True).astype(float)
    X["age"] = cohort.age.fillna(cohort.age.mean()).to_numpy()
    return X.to_numpy(float)


def _toy(seed=0, n=400):
    """A made-up cohort where the truth is known: the confounder raises both the chance of treatment and the outcome, and the treatment itself adds 0.1."""
    r = np.random.default_rng(seed)
    u = r.normal(size=n)
    treated = (r.random(n) < 1 / (1 + np.exp(-(u - 1)))).astype(int)
    y = 0.3 + 0.1 * treated + 0.25 * u + r.normal(scale=0.1, size=n)
    return np.column_stack([u, r.normal(size=n)]), treated, y


# ------------------------------------------------------------------ tasks
@P.task(3, "The Shannon diversity of each sample. Given an array of relative abundances with one row per sample, return -sum(p log p) per row, counting only the entries above zero. "
           "It is the entropy of the community: 0 when one organism takes everything, log(k) when k organisms are equally common.",
        "np.where(p > 0, p * np.log(p), 0).sum(1) with a minus sign.",
        cases(lambda p: shannon(p), lambda: [(np.array([[0.5, 0.5], [1.0, 0.0], [0.25, 0.75]]),), (np.full((2, 4), 0.25),),
                                             (np.random.default_rng(0).dirichlet(np.ones(6), size=5),)],
              label=lambda a: f"{a[0].shape[0]} samples of {a[0].shape[1]} taxa", **SOFT))
def shannon(p):
    p = np.asarray(p, float)
    return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0.0).sum(1)


@P.task(4, "The propensity score: the probability of being treated given the measured confounders. Fit a logistic regression of `treated` on X with LogisticRegression(alpha=1.0, max_iter=2000) and return the fitted probabilities. "
           "Rosenbaum and Rubin's result is that if the confounders are enough to make treatment ignorable, then matching or weighting on this single number is enough too: a many-dimensional adjustment collapses to one dimension.",
        "model.predict_proba(X)[:, 1].",
        cases(lambda X, t: propensity_scores(X, t), lambda: [(_toy()[0], _toy()[1]), (_toy(2, 150)[0], _toy(2, 150)[1])],
              label=lambda a: f"{len(a[1])} samples, {int(a[1].sum())} treated", **SOFT))
def propensity_scores(X, treated):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(alpha=1.0, max_iter=2000).fit(np.asarray(X, float), np.asarray(treated)).predict_proba(np.asarray(X, float))[:, 1]


@P.task(5, "Inverse probability weighting. Weight each treated sample by 1/e and each untreated one by 1/(1-e), so that each stands for the people like it who went the other way, then take the difference of the weighted means "
           "(the Hajek form, dividing by the sum of the weights rather than by n). With `truncate` set, clip the scores into [truncate, 1-truncate] first, because a score near 0 or 1 produces an enormous weight and a very noisy estimate. "
           "Return the estimated average treatment effect.",
        "(y * t / e).sum() / (t / e).sum() minus the same with (1 - t) and (1 - e).",
        cases(lambda y, t, e, c: ipw_ate(y, t, e, c), lambda: [(_toy()[2], _toy()[1], propensity_scores(_toy()[0], _toy()[1]), None),
                                                               (_toy()[2], _toy()[1], propensity_scores(_toy()[0], _toy()[1]), 0.1),
                                                               (_toy(3, 200)[2], _toy(3, 200)[1], propensity_scores(_toy(3, 200)[0], _toy(3, 200)[1]), 0.05)],
              label=lambda a: f"{len(a[0])} samples, truncation {a[3]}", **SOFT))
def ipw_ate(y, treated, scores, truncate=None):
    y = np.asarray(y, float); t = np.asarray(treated, float); e = np.asarray(scores, float)
    if truncate is not None: e = np.clip(e, truncate, 1 - truncate)
    return float((y * t / e).sum() / (t / e).sum() - (y * (1 - t) / (1 - e)).sum() / ((1 - t) / (1 - e)).sum())


@P.task(4, "Standardisation, the other classical adjustment. Within each stratum take the difference in means between treated and untreated, then average those differences weighting each stratum by how many samples it holds. "
           "Strata with no treated or no untreated samples carry no information about the effect and are left out, which is the positivity condition made concrete. Return the estimate.",
        "Loop over np.unique(strata), skipping any stratum missing one of the two groups.",
        cases(lambda y, t, s: stratified_ate(y, t, s), lambda: [(_toy()[2], _toy()[1], (_toy()[0][:, 0] > 0).astype(int)),
                                                                (_toy()[2], _toy()[1], np.digitize(_toy()[0][:, 0], [-1, 0, 1]))],
              label=lambda a: f"{len(set(a[2]))} strata", **SOFT))
def stratified_ate(y, treated, strata):
    y = np.asarray(y, float); t = np.asarray(treated); s = np.asarray(strata)
    diffs, sizes = [], []
    for level in np.unique(s):
        here = s == level
        if t[here].sum() == 0 or (1 - t[here]).sum() == 0: continue
        diffs.append(y[here][t[here] == 1].mean() - y[here][t[here] == 0].mean()); sizes.append(here.sum())
    if not diffs: return float("nan")
    return float(np.average(diffs, weights=sizes))


@P.task(4, "Each person as their own control. For every person who has samples both on and off the exposure, take the difference between their own two means, then average those differences over people. "
           "Every characteristic of a person that does not change over the study, their genetics, their diet, their disease, cancels in the subtraction, whether or not it was measured. Return (estimate, people_used).",
        "Group by subject, keep those with both groups present.",
        cases(lambda y, t, g: within_person_ate(y, t, g), lambda: [(_toy()[2], _toy()[1], np.repeat(np.arange(80), 5)), (_toy(5, 300)[2], _toy(5, 300)[1], np.repeat(np.arange(60), 5))],
              label=lambda a: f"{len(set(a[2]))} people", **SOFT))
def within_person_ate(y, treated, group):
    y = np.asarray(y, float); t = np.asarray(treated); g = np.asarray(group)
    diffs = []
    for person in np.unique(g):
        here = g == person
        if t[here].sum() == 0 or (1 - t[here]).sum() == 0: continue
        diffs.append(y[here][t[here] == 1].mean() - y[here][t[here] == 0].mean())
    return (float(np.mean(diffs)) if diffs else float("nan")), len(diffs)


@P.task(4, "The E-value: how strong an unmeasured confounder would have to be to explain away the result. For a risk ratio RR of at least 1 it is RR + sqrt(RR (RR - 1)), and for a ratio below 1 the same formula applied to 1/RR. "
           "It is the minimum association, on the risk-ratio scale, that the confounder would need with both the exposure and the outcome, over and above everything already adjusted for. A risk ratio of 2 gives 3.4, which is a strong confounder; "
           "a risk ratio of 1.2 gives 1.7, which is the sort of thing that goes unmeasured all the time.",
        "One line, after flipping any ratio below 1.",
        cases(lambda rr: e_value(rr), lambda: [(2.0,), (1.2,), (1.0,), (0.5,), (5.0,)], label=lambda a: f"risk ratio {a[0]:g}", **SOFT))
def e_value(risk_ratio):
    rr = float(risk_ratio)
    if rr < 1: rr = 1 / rr
    return rr + np.sqrt(rr * (rr - 1))
