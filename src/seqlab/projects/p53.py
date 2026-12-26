"""P53: combining studies: inverse-variance pooling, heterogeneity, random effects, meta-regression and small-study effects."""
import numpy as np
import pandas as pd
from scipy import stats

from .. import data
from .core import cases, close, project

P = project("P53", "Combining evidence across studies",
            "Thirteen BCG vaccine trials, thirty-seven studies of passive smoking, and sixteen trials of intravenous magnesium, one of which enrolled 58,050 patients. "
            "Pool them by inverse variance, measure how much they disagree, explain the disagreement where you can, and test whether the small studies are telling the same story as the large ones.",
            "53_meta_analysis")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def _rda(name):
    import rdata
    r = rdata.read_rda(data.fetch(name)); return pd.DataFrame(r[list(r)[0]])


def load_bcg():
    """The BCG trials: a table with the counts in each arm, the absolute latitude of the trial, and the log risk ratio with its variance."""
    d = _rda("bcg_trials").reset_index(drop=True)
    for c in ("tpos", "tneg", "cpos", "cneg", "ablat", "year"): d[c] = d[c].astype(float)
    d["yi"], d["vi"] = log_risk_ratio(d.tpos, d.tneg, d.cpos, d.cneg)
    return d


def load_passive_smoking():
    """Studies of lung cancer in non-smokers living with a smoker, with log odds ratios and variances as published."""
    d = _rda("passive_smoking").reset_index(drop=True)
    for c in ("yi", "vi", "year", "cases"): d[c] = d[c].astype(float)
    return d


def load_magnesium():
    """Trials of intravenous magnesium after a heart attack. Returns the table with the log odds ratio and variance, using a half-count correction for the zero cells."""
    d = _rda("magnesium_trials").reset_index(drop=True)
    for c in ("ai", "n1i", "ci", "n2i", "year"): d[c] = d[c].astype(float)
    a, b, c_, e = d.ai + 0.5, d.n1i - d.ai + 0.5, d.ci + 0.5, d.n2i - d.ci + 0.5
    d["yi"] = np.log((a * e) / (b * c_)); d["vi"] = 1 / a + 1 / b + 1 / c_ + 1 / e
    d["size"] = d.n1i + d.n2i
    return d


def _toy(seed=0, k=12, tau=0.3):
    r = np.random.default_rng(seed)
    v = r.uniform(0.01, 0.4, k)
    y = 0.5 + r.normal(scale=tau, size=k) + r.normal(scale=np.sqrt(v))
    return y, v


# ------------------------------------------------------------------ tasks
@P.task(3, "From a two-by-two table to an effect on the log scale. Given cases and non-cases in the treated and control arms, return (yi, vi): the log risk ratio log((a/(a+b)) / (c/(c+d))) and its variance 1/a - 1/(a+b) + 1/c - 1/(c+d). "
           "The log scale is used because the sampling distribution of a ratio is skewed and that of its logarithm is nearly normal, which is what every pooling formula assumes.",
        "Work in arrays; both returns are vectors with one entry per study.",
        cases(lambda a, b, c, d: log_risk_ratio(a, b, c, d), lambda: [(np.array([4.0, 6, 3]), np.array([119.0, 300, 228]), np.array([11.0, 29, 11]), np.array([128.0, 274, 209])),
                                                                      (np.array([50.0]), np.array([50.0]), np.array([25.0]), np.array([75.0]))],
              label=lambda a: f"{len(np.atleast_1d(a[0]))} studies", **SOFT))
def log_risk_ratio(tpos, tneg, cpos, cneg):
    a, b, c, d = (np.asarray(x, float) for x in (tpos, tneg, cpos, cneg))
    yi = np.log((a / (a + b)) / (c / (c + d)))
    vi = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    return yi, vi


@P.task(4, "Pool the studies, assuming they all estimate the same thing. Weight each by the reciprocal of its variance and return (estimate, standard_error): the weighted mean sum(w y)/sum(w) and 1/sqrt(sum(w)). "
           "Inverse-variance weighting is the best linear unbiased combination when the studies share a true effect, and it is the whole of fixed-effect meta-analysis.",
        "w = 1 / v.",
        cases(lambda y, v: fixed_effect(y, v), lambda: [_toy(), _toy(1, 6, 0.0), (np.array([0.2, 0.4]), np.array([0.01, 0.25]))],
              label=lambda a: f"{len(a[0])} studies", **SOFT))
def fixed_effect(y, v):
    y = np.asarray(y, float); w = 1 / np.asarray(v, float)
    return float((w * y).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


@P.task(5, "Measure the disagreement. Return (Q, tau2, I2). Q is sum(w (y - fixed)^2), which under a common true effect follows a chi-squared distribution with k-1 degrees of freedom, so Q much larger than k-1 means the studies differ by more than sampling error. "
           "tau2 is the DerSimonian-Laird estimate of the variance of the true effects, max(0, (Q - (k-1)) / C) with C = sum(w) - sum(w^2)/sum(w). I2 is max(0, (Q - (k-1)) / Q), the share of the variability that is not sampling error.",
        "Compute the fixed-effect estimate first, then the three in order.",
        cases(lambda y, v: heterogeneity(y, v), lambda: [_toy(), _toy(1, 6, 0.0), _toy(2, 20, 0.8)], label=lambda a: f"{len(a[0])} studies", **SOFT))
def heterogeneity(y, v):
    y = np.asarray(y, float); v = np.asarray(v, float); w = 1 / v; k = len(y)
    Q = float((w * (y - fixed_effect(y, v)[0]) ** 2).sum())
    C = w.sum() - (w ** 2).sum() / w.sum()
    return Q, float(max(0.0, (Q - (k - 1)) / C)), float(max(0.0, (Q - (k - 1)) / Q))


@P.task(4, "Pool them again, allowing the true effect to differ between studies. Add tau2 to every variance before weighting, so that a very precise study can no longer dominate, and return (estimate, standard_error). "
           "The interval this gives is for the mean of the true effects, not for the effect in any one setting.",
        "w = 1 / (v + tau2) with tau2 from heterogeneity.",
        cases(lambda y, v: random_effects(y, v), lambda: [_toy(), _toy(1, 6, 0.0), _toy(3, 15, 0.5)], label=lambda a: f"{len(a[0])} studies", **SOFT))
def random_effects(y, v):
    tau2 = heterogeneity(y, v)[1]
    return fixed_effect(y, np.asarray(v, float) + tau2)


@P.task(5, "Explain the disagreement. Fit a weighted regression of the study effects on study-level covariates X, with weights 1/(v + tau2), and return (coefficients, standard_errors, residual_I2). "
           "Add a column of ones yourself for the intercept. The residual I2 is computed from the weighted residual sum of squares against k - p degrees of freedom, and says how much heterogeneity the covariates did not explain.",
        "b = solve(X' W X, X' W y); the standard errors are the square roots of the diagonal of inv(X' W X).",
        cases(lambda y, v, x: meta_regression(y, v, x), lambda: [(*_toy(), np.arange(12.0)), (*_toy(3, 15, 0.5), np.linspace(0, 1, 15))],
              label=lambda a: f"{len(a[0])} studies, one covariate", **SOFT))
def meta_regression(y, v, covariates):
    y = np.asarray(y, float); v = np.asarray(v, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(covariates, float).reshape(len(y), -1)])
    w = 1 / (v + heterogeneity(y, v)[1]); W = np.diag(w)
    A = X.T @ W @ X; b = np.linalg.solve(A, X.T @ W @ y)
    residual = y - X @ b; Q = float((w * residual ** 2).sum()); df = len(y) - X.shape[1]
    return b, np.sqrt(np.diag(np.linalg.inv(A))), float(max(0.0, (Q - df) / Q))


@P.task(4, "Egger's test for small-study effects. Regress each study's effect divided by its standard error on the reciprocal of that standard error, by ordinary least squares, and return (intercept, p_value). "
           "If small and large studies agree, the intercept is zero; a non-zero intercept means the smaller studies report systematically different effects, which publication bias produces but so can genuine differences in how small studies are run.",
        "scipy.stats.linregress(1 / se, y / se) gives the intercept and its standard error.",
        cases(lambda y, v: egger_test(y, v), lambda: [_toy(), _toy(4, 25, 0.2), (np.array([0.5, 0.4, 0.1, 0.05]), np.array([0.3, 0.2, 0.01, 0.005]))],
              label=lambda a: f"{len(a[0])} studies", **SOFT))
def egger_test(y, v):
    se = np.sqrt(np.asarray(v, float)); fit = stats.linregress(1 / se, np.asarray(y, float) / se)
    return float(fit.intercept), float(2 * stats.t.sf(abs(fit.intercept / fit.intercept_stderr), len(se) - 2))


def summarise(y, v, label="studies"):
    """Everything at once, as one row: the fixed and random estimates with intervals, and the heterogeneity."""
    fm, fse = fixed_effect(y, v); rm, rse = random_effects(y, v); Q, tau2, I2 = heterogeneity(y, v)
    return pd.DataFrame([dict(set=label, k=len(y), fixed=fm, fixed_lo=fm - 1.96 * fse, fixed_hi=fm + 1.96 * fse,
                              random=rm, random_lo=rm - 1.96 * rse, random_hi=rm + 1.96 * rse,
                              Q=Q, p_Q=float(stats.chi2.sf(Q, len(y) - 1)), tau2=tau2, I2=I2)])


def by_centre(outcome="dysbiosis", minimum=5):
    """The HMP2 cohort of notebook 52 treated as five studies, one per clinical centre: the difference in the outcome between exposed and unexposed samples, with its standard error."""
    from .p52 import load_cohort
    cohort = load_cohort(); rows = []
    for site, g in cohort.groupby("site"):
        a = g[g.antibiotic == 1][outcome]; b = g[g.antibiotic == 0][outcome]
        if len(a) < minimum or len(b) < minimum: continue
        rows.append(dict(centre=site, n=len(g), exposed=len(a), yi=float(a.mean() - b.mean()),
                         vi=float(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))))
    return pd.DataFrame(rows)
