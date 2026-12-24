"""P25: fine-mapping and colocalisation. Real genotypes and expression of 445 people; a second trait is simulated on the same genotypes."""
import numpy as np
import pandas as pd
from scipy import special, stats

from .. import data, io
from .core import cases, project

P = project("P25", "Fine-mapping and colocalisation",
            "An association points at a region, not at a variant: neighbours in linkage disequilibrium share the signal. Compute Bayes factors for every variant, turn them into "
            "probabilities and credible sets, and ask whether two traits share one causal variant.", "25_finemapping_colocalisation")

GENES = ["ENSG00000168461", "ENSG00000166401", "ENSG00000134759", "ENSG00000101751", "ENSG00000167220"]     # chromosome 18 genes with strong eQTLs in these data


def symbol(gene):
    """Gene symbol from the annotation table used elsewhere in the course."""
    a = pd.read_csv(data.fetch("gene_annotation")); hit = a[a.iloc[:, 0] == gene]
    return str(hit.symbol.iloc[0]) if len(hit) and "symbol" in a else gene


def residualise(M, C):
    """Remove the columns of C (and a constant) from every column of M by least squares."""
    C = np.column_stack([np.ones(len(C)), C]); return M - C @ np.linalg.lstsq(C, M, rcond=None)[0]


def load_region(gene="ENSG00000168461", window=250_000, max_variants=5000):
    """Variants within `window` of a gene's start: genotypes (people × variants) and expression, both with covariates removed; positions; variant ids."""
    people = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t")["#IID"].tolist()
    expr = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); expr = expr[expr["#chr"] == "chr18"]; row = expr[expr.gene_id.str.split(".").str[0] == gene].iloc[0]
    var = pd.read_csv(data.fetch("geuvadis_pvar"), sep="\t", comment="#", header=None, usecols=[1, 2], names=["pos", "id"])
    idx = np.flatnonzero((var.pos > row.end - window) & (var.pos < row.end + window))
    G = np.asarray(io.Pgen(data.fetch("geuvadis_pgen")).read(idx), float)
    if G.shape[0] != len(people): G = G.T
    ok = ~np.isnan(G).any(0) & (G.std(0) > 0); G, idx = G[:, ok], idx[ok]
    if G.shape[1] > max_variants: keep = np.linspace(0, G.shape[1] - 1, max_variants).astype(int); G, idx = G[:, keep], idx[keep]
    cov = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[people].to_numpy(float).T
    return residualise(G, cov), residualise(row[people].to_numpy(float)[:, None], cov)[:, 0], var.pos.to_numpy()[idx], var.id.to_numpy()[idx], int(row.end)


def condition_on(X, y, j):
    """Remove variant j from the trait and from every other variant, so that what is left is the signal it does not explain."""
    x = X[:, j]; return X - np.outer(x, (x @ X) / (x @ x)), y - x * (x @ y) / (x @ x)


def _small(seed=0, n=200, m=30):
    r = np.random.default_rng(seed); base = r.binomial(2, 0.3, (n, 6)).astype(float); X = base[:, r.integers(0, 6, m)].copy(); flip = r.random((n, m)) < 0.08; X[flip] = r.binomial(2, 0.3, flip.sum())
    X = X - X.mean(0); y = 0.5 * X[:, 4] + r.normal(0, 1, n); return X, y - y.mean()


@P.task(3, "`X` holds centred genotypes (people × variants) and `y` a centred trait. For every variant on its own, fit y = b·x and return (b, se): the slopes and their standard errors, "
           "with the residual variance estimated on n − 2 degrees of freedom.",
        "b = x·y / x·x. The residual sum of squares is y·y − b²·x·x, and se = sqrt(RSS / (n − 2) / x·x). All variants at once with X.T @ y and (X**2).sum(0).",
        cases(lambda *a: marginal_effects(*a), lambda: [_small(0), _small(1, 80, 12)], same=lambda u, v: np.allclose(u[0], v[0]) and np.allclose(u[1], v[1]), label=lambda a: f"{a[0].shape[0]} people, {a[0].shape[1]} variants"))
def marginal_effects(X, y):
    xx = (X ** 2).sum(0); b = X.T @ y / xx; rss = y @ y - b ** 2 * xx
    return b, np.sqrt(rss / (len(y) - 2) / xx)


@P.task(4, "Return Wakefield's approximate Bayes factor on a log scale, for each variant: the evidence for an effect drawn from a normal prior with standard deviation `prior_sd`, against no effect. "
           "With V = se², W = prior_sd² and z = b / se: log ABF = ½·log(V / (V + W)) + ½·z²·W / (V + W).",
        "Work in logs throughout: for a strong signal the Bayes factor itself overflows.", cases(lambda *a: log_bayes_factor(*a), [(np.array([0.5, 0.0, -0.2]), np.array([0.1, 0.1, 0.05]), 0.15), (np.array([3.0]), np.array([0.05]), 0.2), (np.linspace(-1, 1, 9), np.full(9, 0.3), 0.15)]))
def log_bayes_factor(b, se, prior_sd=0.15):
    V, W = se ** 2, prior_sd ** 2; return 0.5 * np.log(V / (V + W)) + 0.5 * (b / se) ** 2 * W / (V + W)


@P.task(3, "Assume exactly one variant in the region is causal, each equally likely beforehand. Return the posterior probability of each variant from the log Bayes factors.",
        "Each probability is its Bayes factor divided by the sum. Subtract the largest log value before exponentiating, or use scipy.special.logsumexp.",
        cases(lambda l: posterior_probabilities(l), [(np.array([0.0, 0.0, 0.0]),), (np.array([800.0, 795.0, 10.0]),), (np.array([-3.0, 2.0, 2.0, 1.0, -8.0]),)]))
def posterior_probabilities(log_bf):
    return np.exp(log_bf - special.logsumexp(log_bf))


def _coverage(fn):
    X, y, pos, ids, tss = load_region(); r = np.random.default_rng(0); inside = 0; sizes = []; n = 200
    for _ in range(n):
        causal = int(r.integers(X.shape[1])); x = X[:, causal]; sim = 0.45 * x / x.std() + r.normal(0, 1, len(x)); sim -= sim.mean(); b, se = marginal_effects(X, sim)
        s = np.asarray(fn(posterior_probabilities(log_bayes_factor(b, se)), 0.95)).astype(int); inside += causal in set(s.tolist()); sizes.append(len(s))
    cover = inside / n
    return (1.0 if 0.9 <= cover and np.median(sizes) <= 60 else 0.5 if cover >= 0.8 else 0.0), (f"200 simulated traits on the real genotypes, each with one causal variant: your 95% sets contain it {cover:.0%} of the time, "
                                                                                             f"with a median of {int(np.median(sizes))} variants per set. Full marks: at least 90% with a median of at most 60.")


@P.task(4, "Return the indices of the smallest set of variants whose posterior probabilities add up to at least `level`: the credible set. Take variants from the most probable downwards.",
        "np.argsort(-pip), np.cumsum, and np.searchsorted for where the running total first reaches the level.", _coverage)
def credible_set(pip, level=0.95):
    order = np.argsort(-pip); return order[:int(np.searchsorted(np.cumsum(pip[order]), level - 1e-12) + 1)]


def _coloc_cases():
    a = np.array([0.0, 0, 12, 0, 0]); return [(a, a, 1e-4, 1e-4, 1e-5), (a, np.array([12.0, 0, 0, 0, 0]), 1e-4, 1e-4, 1e-5), (a, np.zeros(5), 1e-4, 1e-4, 1e-5), (np.zeros(5), np.zeros(5), 1e-4, 1e-4, 1e-5), (np.array([3.0, 9, 8, 1]), np.array([2.0, 7, 9, 0]), 1e-4, 1e-4, 5e-6)]


@P.task(6, "Colocalisation. Given log Bayes factors of the same variants for two traits, return the posterior probabilities of five hypotheses as an array: H0 no association; H1 only trait 1; H2 only trait 2; "
           "H3 both, with different causal variants; H4 both, with the same causal variant. Each has at most one causal variant per trait. Prior per variant: p1 for trait 1 only, p2 for trait 2 only, p12 for both.",
        "Unnormalised: H0 = 1; H1 = p1·ΣBF1; H2 = p2·ΣBF2; H4 = p12·Σ(BF1·BF2); H3 = p1·p2·(ΣBF1·ΣBF2 − Σ(BF1·BF2)). Compute every term as a log with logsumexp, then normalise. "
        "For H3, logsumexp accepts weights b=[1, −1].",
        cases(lambda *a: coloc_posteriors(*a), _coloc_cases, label=lambda a: f"{len(a[0])} variants"))
def coloc_posteriors(log_bf1, log_bf2, p1=1e-4, p2=1e-4, p12=1e-5):
    s1, s2, s12 = special.logsumexp(log_bf1), special.logsumexp(log_bf2), special.logsumexp(log_bf1 + log_bf2)
    diff = special.logsumexp([s1 + s2, s12], b=[1, -1]) if s1 + s2 > s12 else -np.inf
    h = np.array([0.0, np.log(p1) + s1, np.log(p2) + s2, np.log(p1) + np.log(p2) + diff, np.log(p12) + s12])
    return np.exp(h - special.logsumexp(h))


# Pairs of neighbouring genes that both have a strong eQTL in these data, found with neighbouring_eqtl_pairs() (a scan of several minutes).
REAL_PAIRS = {"PPP4R1 and RAB31": ("ENSG00000154845", "ENSG00000168461"), "SEH1L and CEP192": ("ENSG00000085415", "ENSG00000101639"), "DSC3 and DSC2": ("ENSG00000134762", "ENSG00000134755"),
              "TUBB6 and SLMO1": ("ENSG00000176014", "ENSG00000141391"), "ROCK1P1 and USP14": ("ENSG00000263006", "ENSG00000101557"), "USP14 and THOC1": ("ENSG00000101557", "ENSG00000079134"),
              "SS18 and TAF4B": ("ENSG00000141380", "ENSG00000141384")}


def load_pair(gene_a, gene_b, window=250_000, max_variants=5000):
    """Two genes measured in the same people: the variants within `window` of gene_a, and the expression of both genes, covariates removed. For colocalisation of two real traits."""
    people = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t")["#IID"].tolist(); cov = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[people].to_numpy(float).T
    expr = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); expr = expr[expr["#chr"] == "chr18"]; expr = expr.set_index(expr.gene_id.str.split(".").str[0])
    X, y_a, pos, ids, tss = load_region(gene_a, window, max_variants)
    return X, y_a, residualise(expr.loc[gene_b, people].to_numpy(float)[:, None], cov)[:, 0], pos, ids


def neighbouring_eqtl_pairs(max_distance=200_000, min_z=6.0):
    """Pairs of chromosome 18 genes that lie close together and both have a strong eQTL in the first gene's window, with coloc's five posteriors for each pair."""
    people = pd.read_csv(data.fetch("geuvadis_psam"), sep="\t")["#IID"].tolist(); cov = pd.read_csv(data.fetch("geuvadis_cov"), sep="\t", index_col=0)[people].to_numpy(float).T
    expr = pd.read_csv(data.fetch("geuvadis_expr"), sep="\t"); expr = expr[expr["#chr"] == "chr18"].sort_values("end"); ids = expr.gene_id.str.split(".").str[0].to_numpy(); ends = expr.end.to_numpy()
    Y = residualise(expr[people].to_numpy(float).T, cov); rows = []
    for i in range(len(ids)):
        near = [j for j in range(i + 1, len(ids)) if ends[j] - ends[i] <= max_distance]
        if not near: continue
        X, _, pos, _, _ = load_region(ids[i]); stats_ = {}
        for j in [i] + near: b, se = marginal_effects(X, Y[:, j]); stats_[j] = (b / se, log_bayes_factor(b, se))
        if np.abs(stats_[i][0]).max() < min_z: continue
        for j in near:
            if np.abs(stats_[j][0]).max() < min_z: continue
            post = coloc_posteriors(stats_[i][1], stats_[j][1]); la, lb = int(np.abs(stats_[i][0]).argmax()), int(np.abs(stats_[j][0]).argmax())
            rows.append(dict(gene_a=ids[i], gene_b=ids[j], distance=int(ends[j] - ends[i]), z_a=float(np.abs(stats_[i][0]).max()), z_b=float(np.abs(stats_[j][0]).max()),
                             lead_r2=float(np.corrcoef(X[:, la], X[:, lb])[0, 1] ** 2), distinct=float(post[3]), shared=float(post[4])))
    return pd.DataFrame(rows)
