"""P55: dose-response curves: the four-parameter logistic, EC50 with an honest interval, a shared slope for relative potency, and LD50 from counts."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .. import data
from .core import cases, close, project

P = project("P55", "Reading a dose-response curve",
            "Five real assays: ryegrass roots under ferulic acid, two herbicides on Sinapis alba, tobacco budworms counted dead, an androgen-receptor assay repeated six times, and lettuce that grows faster at low doses. "
            "Fit the four-parameter logistic curve, put an honest interval on EC50, hold the slope in common to compare two compounds, and fit LD50 from counts with the binomial likelihood.", "55_dose_response")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))


def load_ryegrass():
    """Root length (cm) against the concentration of ferulic acid (mM). Returns (conc, length)."""
    d = pd.read_csv(data.fetch("ryegrass_roots")); return d.conc.to_numpy(float), d.rootl.to_numpy(float)


def load_salba():
    """Dry matter against dose (g/ha) for two herbicides. Returns {herbicide: (dose, dry_matter)}."""
    d = pd.read_csv(data.fetch("salba_herbicides"))
    return {h: (g.Dose.to_numpy(float), g.DryMatter.to_numpy(float)) for h, g in d.groupby("Herbicide")}


def load_budworm():
    """Tobacco budworms dead out of 20 at six doses. Returns {sex: (dose, dead, total)}."""
    d = pd.read_csv(data.fetch("budworm_mortality"))
    return {{"M": "male", "F": "female"}[s]: (g.dose.to_numpy(float), g.numdead.to_numpy(int), g.total.to_numpy(int)) for s, g in d.groupby("sex")}


def load_vinclozolin():
    """The same androgen-receptor assay run six times. Returns {experiment: (conc, effect)}."""
    d = pd.read_csv(data.fetch("vinclozolin_ar"))
    return {int(e): (g.conc.to_numpy(float), g.effect.to_numpy(float)) for e, g in d.groupby("exper")}


def load_lettuce():
    """Lettuce weight against dose, where the lowest doses raise growth. Returns (conc, weight)."""
    d = pd.read_csv(data.fetch("lettuce_hormesis")); return d.conc.to_numpy(float), d.weight.to_numpy(float)


def start_values(x, y):
    """Sensible starting values (top, bottom, ec50, hill) for a decreasing curve: the response at zero dose, the response at the highest doses, the geometric mean of the positive doses, and a slope of 2."""
    x, y = np.asarray(x, float), np.asarray(y, float); pos = x > 0
    top = float(np.median(y[x == 0])) if (x == 0).any() else float(np.max(y))
    bottom = float(np.median(y[x >= np.quantile(x[pos], 0.8)]))
    return top, bottom, float(np.exp(np.mean(np.log(x[pos])))), 2.0


# ------------------------------------------------------------------ tasks
_PARAMS = [(10.0, 1.0, 5.0, 2.0), (1.0, 0.0, 0.3, 1.0), (4.0, 0.5, 60.0, 4.0)]


@P.task(3, "The four-parameter logistic curve. For a dose `x` (an array, zero allowed) return bottom + (top − bottom) / (1 + (x / ec50)^hill). "
           "At a dose of zero the answer is `top`, at a very large dose it approaches `bottom`, and at x = ec50 it is exactly halfway between them.",
        "np.where(x > 0, ..., top) keeps the zero dose out of the power.",
        cases(lambda x, t, b, e, h: four_pl(x, t, b, e, h), lambda: [(np.array([0.0, 1.0, 5.0, 25.0, 1e4]), *_PARAMS[0]), (np.linspace(0, 2, 7), *_PARAMS[1]), (np.array([0.0, 10.0, 60.0, 300.0]), *_PARAMS[2])],
              label=lambda a: f"{len(a[0])} doses, EC50 {a[3]:g}, Hill {a[4]:g}"))
def four_pl(x, top, bottom, ec50, hill):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"): ratio = np.where(x > 0, np.power(np.where(x > 0, x, 1.0) / ec50, hill), 0.0)
    ratio = np.where(np.isfinite(ratio), ratio, np.inf)
    return bottom + (top - bottom) / (1.0 + ratio)


def _fit_cases():
    sa = load_salba(); return [load_ryegrass(), sa["Glyphosate"], sa["Bentazone"], load_lettuce()]


@P.task(4, "Fit the curve by least squares. Return (top, bottom, ec50, hill) that minimise the sum of squared differences between the measured response and your `four_pl`. "
           "Start from `start_values(x, y)` and use `scipy.optimize.least_squares` on the residuals; no bounds are needed.",
        "optimize.least_squares(lambda p: four_pl(x, *p) - y, start_values(x, y), x_scale='jac', max_nfev=20000).x",
        cases(lambda x, y: fit_four_pl(x, y), _fit_cases, label=lambda a: f"{len(a[0])} measurements at {len(set(a[0]))} doses", **SOFT))
def fit_four_pl(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = optimize.least_squares(lambda p: four_pl(x, *p) - y, start_values(x, y), x_scale="jac", max_nfev=20000)
    return tuple(float(v) for v in r.x)


def rss_at(x, y, log_ec50):
    """The smallest residual sum of squares when EC50 is held at exp(log_ec50) and the other three parameters are free."""
    t, b, _, h = start_values(x, y)
    r = optimize.least_squares(lambda p: four_pl(x, p[0], p[1], np.exp(log_ec50), p[2]) - y, [t, b, h], x_scale="jac", max_nfev=20000)
    return float((r.fun ** 2).sum())


@P.task(4, "An honest interval for EC50. The least-squares interval is the set of EC50 values whose best residual sum of squares stays below RSS_min · (1 + F / (n − 4)), with F the 0.95 quantile of the F distribution "
           "with 1 and n − 4 degrees of freedom. Search on the log scale with `rss_at(x, y, log_ec50)` (given) and return (low, high). This interval is not symmetric around the estimate; the usual ± 1.96 standard errors is.",
        "Two calls to scipy.optimize.brentq, one each side of log(ec50), on rss_at(...) - threshold.",
        cases(lambda x, y: ec50_interval(x, y), lambda: _fit_cases()[:3], label=lambda a: f"{len(a[0])} measurements", **SOFT))
def ec50_interval(x, y, level=0.95):
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    centre = np.log(fit_four_pl(x, y)[2]); best = rss_at(x, y, centre)
    limit = best * (1.0 + stats.f.ppf(level, 1, n - 4) / (n - 4))
    return interval_edge(x, y, centre, limit, -1), interval_edge(x, y, centre, limit, +1)


def interval_edge(x, y, centre, limit, direction, reach=8.0):
    """Walk out from the estimate until the residual sum of squares passes the limit, then bisect. Returns 0 or infinity when it never passes: the data do not bound EC50 on that side."""
    step = 0.5
    while step <= reach:
        if rss_at(x, y, centre + direction * step) > limit:
            e = optimize.brentq(lambda v: rss_at(x, y, v) - limit, centre, centre + direction * step); return float(np.exp(e))
        step *= 2
    return 0.0 if direction < 0 else float("inf")


@P.task(3, "LD50 from counts. `dead` out of `total` animals died at each dose. Fit log(p / (1 − p)) = a + b·log(dose) by maximising the binomial log-likelihood Σ dead·log p + (total − dead)·log(1 − p), "
           "and return (ld50, b): the dose where half die, exp(−a / b), and the slope. Fitting the observed fractions by least squares instead would weight a dose with one death like a dose with nineteen.",
        "optimize.minimize on the negative log-likelihood, starting from [0, 1]; p = 1 / (1 + exp(-(a + b*log(dose)))).",
        cases(lambda d, k, n: ld50(d, k, n), lambda: [*load_budworm().values(), (np.array([1.0, 2, 4, 8, 16]), np.array([0, 3, 9, 16, 19]), np.full(5, 20))],
              label=lambda a: f"{len(a[0])} doses, {int(a[1].sum())} of {int(a[2].sum())} dead", **SOFT))
def ld50(dose, dead, total):
    dose, dead, total = np.asarray(dose, float), np.asarray(dead, float), np.asarray(total, float); lx = np.log(dose)

    def neg(p):
        z = p[0] + p[1] * lx; lp = -np.logaddexp(0.0, -z); lq = -np.logaddexp(0.0, z)
        return -float(dead @ lp + (total - dead) @ lq)
    r = optimize.minimize(neg, [0.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
    r = optimize.minimize(neg, r.x, method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-14, maxiter=20000))
    return float(np.exp(-r.x[0] / r.x[1])), float(r.x[1])


@P.task(3, "A slope held in common. Two compounds measured on the same plate share a top, a bottom and a Hill slope, and differ only in EC50. Fit the five parameters to both curves at once "
           "(stack the residuals of the two datasets) and return (ec50_1, ec50_2, hill). Only with a shared slope does one potency ratio describe the whole curve.",
        "Five parameters: top, bottom, ec50_1, ec50_2, hill. np.concatenate the two residual vectors.",
        cases(lambda a, b, c, d: shared_hill(a, b, c, d), lambda: [(*load_salba()["Glyphosate"], *load_salba()["Bentazone"]), (*load_ryegrass(), *load_lettuce())],
              label=lambda a: f"{len(a[0])} and {len(a[2])} measurements", **SOFT))
def shared_hill(x1, y1, x2, y2):
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
    t, b, e, h = start_values(np.concatenate([x1, x2]), np.concatenate([y1, y2]))

    def resid(p): return np.concatenate([four_pl(x1, p[0], p[1], p[2], p[4]) - y1, four_pl(x2, p[0], p[1], p[3], p[4]) - y2])
    r = optimize.least_squares(resid, [t, b, e, e, h], x_scale="jac", max_nfev=20000)
    return float(r.x[2]), float(r.x[3]), float(r.x[4])


# ------------------------------------------------------------------ helpers the notebook uses
def between_run_ec50():
    """Fit each of the six androgen-receptor experiments on its own. Returns a table with the EC50, its 95% interval and the number of measurements."""
    rows = []
    for e, (x, y) in load_vinclozolin().items():
        p = fit_four_pl(x, y); lo, hi = ec50_interval(x, y); rows.append(dict(experiment=e, n=len(x), ec50=p[2], low=lo, high=hi))
    return pd.DataFrame(rows)


def hormesis_gain():
    """The lettuce assay: the mean weight in the controls, at the two lowest positive doses, and what the fitted curve says the top is."""
    x, y = load_lettuce(); low = (x > 0) & (x <= np.sort(np.unique(x[x > 0]))[1])
    return dict(control=float(y[x == 0].mean()), low_dose=float(y[low].mean()), fitted_top=float(fit_four_pl(x, y)[0]))


def fit_fixed_bottom(x, y, bottom=0.0):
    """Fit with the bottom held at a value instead of estimated. Returns (top, ec50, hill)."""
    x, y = np.asarray(x, float), np.asarray(y, float); t, _, e, h = start_values(x, y)
    r = optimize.least_squares(lambda p: four_pl(x, p[0], bottom, p[1], p[2]) - y, [t, e, h], x_scale="jac", max_nfev=20000)
    return tuple(float(v) for v in r.x)


def shared_curve(x1, y1, x2, y2):
    """Fit two datasets with a common top, bottom and Hill slope. Returns (top, bottom, ec50_1, ec50_2, hill, rss)."""
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
    t, b, e, h = start_values(np.concatenate([x1, x2]), np.concatenate([y1, y2]))

    def resid(p): return np.concatenate([four_pl(x1, p[0], p[1], p[2], p[4]) - y1, four_pl(x2, p[0], p[1], p[3], p[4]) - y2])
    r = optimize.least_squares(resid, [t, b, e, e, h], x_scale="jac", max_nfev=20000)
    return (*(float(v) for v in r.x), float((r.fun ** 2).sum()))


def parallel_test(x1, y1, x2, y2):
    """Compare the parallel fit (one top, bottom and slope for both) with two free curves. Returns (f, p, rss_shared, rss_free)."""
    free = sum(float(((np.asarray(y, float) - four_pl(np.asarray(x, float), *fit_four_pl(x, y))) ** 2).sum()) for x, y in ((x1, y1), (x2, y2)))
    shared = shared_curve(x1, y1, x2, y2)[5]; n = len(x1) + len(x2)
    f = ((shared - free) / 3) / (free / (n - 8))
    return float(f), float(stats.f.sf(f, 3, n - 8)), shared, free
