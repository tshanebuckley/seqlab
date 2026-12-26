"""P14: selection and the molecular clock: counting synonymous sites, dN/dS, and dating an outbreak from sampling times."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .. import data, io
from .core import cases, close, project

P = project("P14", "Selection and the clock",
            "Twenty Zika virus genomes sampled between 2013 and 2016, each carrying the same 3,423-codon polyprotein. "
            "Count synonymous and non-synonymous sites from the genetic code, correct for multiple hits, estimate dN/dS, and date the outbreak's common ancestor from the sampling times alone.",
            "14_selection_and_clock")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))
BASES = "TCAG"
CODE = {"".join(c): a for c, a in zip(itertools.product(BASES, repeat=3), "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
SENSE = {c: a for c, a in CODE.items() if a != "*"}


def longest_orf(sequence):
    """The longest open reading frame in any of the three forward frames, as a string of whole codons without its stop."""
    best = ""
    for frame in range(3):
        i = frame
        while i < len(sequence) - 2:
            if sequence[i:i + 3] == "ATG":
                j = i
                while j < len(sequence) - 2 and CODE.get(sequence[j:j + 3], "X") != "*": j += 3
                if j - i > len(best): best = sequence[i:j]
                i = j
            i += 3
    return best


def load_zika(length=10269):
    """The genomes whose polyprotein is complete and unambiguous. Returns (coding sequences by strain, a table with the sampling date as a year and the place)."""
    genomes = {k: v.upper() for k, v in io.read_fasta(data.fetch("zika_genomes")).items()}
    meta = pd.read_csv(data.fetch("zika_meta"), sep=None, engine="python").set_index("strain")
    coding = {k: longest_orf(v) for k, v in genomes.items()}
    keep = [k for k, v in coding.items() if len(v) == length and set(v) <= set("ACGT") and k in meta.index]
    rows = []
    for k in keep:
        year, month, day = meta.loc[k, "date"].split("-")
        rows.append(dict(strain=k, year=int(year) + (int("06" if month == "XX" else month) - 0.5) / 12,
                         date=meta.loc[k, "date"], country=meta.loc[k, "country"]))
    return {k: coding[k] for k in keep}, pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def simulate(n_codons=1500, omega=0.3, divergence=0.1, seed=0):
    """Two coding sequences separated by a known amount of evolution, where non-synonymous changes are accepted with probability `omega`.
    Returns (ancestor, descendant). Used to check that the estimator returns the omega it was given."""
    r = np.random.default_rng(seed); senses = sorted(SENSE)
    ancestor = [senses[i] for i in r.integers(0, len(senses), n_codons)]
    descendant = list(ancestor)
    for _ in range(int(divergence * n_codons * 3)):
        i = int(r.integers(0, n_codons)); pos = int(r.integers(0, 3))
        base = BASES[int(r.integers(0, 4))]
        new = descendant[i][:pos] + base + descendant[i][pos + 1:]
        if new not in SENSE: continue
        if CODE[new] != CODE[descendant[i]] and r.random() > omega: continue
        descendant[i] = new
    return "".join(ancestor), "".join(descendant)


# ------------------------------------------------------------------ tasks
@P.task(4, "Counting sites in one codon. Of the nine single-base changes a codon can undergo, some leave the amino acid alone. Return (S, N): the number of synonymous sites, which is the sum over the three positions of (synonymous changes at that position) / 3, "
           "and the number of non-synonymous sites, which is 3 - S. A change to a stop codon counts as non-synonymous here. So TTT has about 0.33 synonymous sites and CTA about 1.33, which is why a gene's synonymous site count is not simply a third of its length.",
        "Loop over the three positions and the four bases, comparing CODE entries.",
        cases(lambda c: codon_sites(c), lambda: [("TTT",), ("CTA",), ("ATG",), ("GGG",), ("TGG",)], label=lambda a: f"codon {a[0]} ({CODE[a[0]]})", **SOFT))
def codon_sites(codon):
    s = 0.0
    for position in range(3):
        s += sum(1 for b in BASES if b != codon[position] and CODE[codon[:position] + b + codon[position + 1:]] == CODE[codon]) / 3
    return s, 3 - s


@P.task(5, "Counting differences between two codons. Return (Sd, Nd), the synonymous and non-synonymous differences. If the codons differ at one position that is easy. If they differ at two or three, the changes could have happened in any order, "
           "and the intermediate codons differ between orders, so average over all the orderings, skipping any path that passes through a stop codon. Two codons that differ everywhere have six possible paths.",
        "itertools.permutations over the differing positions; walk each path one base at a time.",
        cases(lambda a, b: codon_differences(a, b), lambda: [("TTT", "TTC"), ("TTT", "GTA"), ("ATG", "GTA"), ("AAA", "AAA"), ("CTT", "ATC")],
              label=lambda a: f"{a[0]} to {a[1]}", **SOFT))
def codon_differences(first, second):
    differing = [i for i in range(3) if first[i] != second[i]]
    if not differing: return 0.0, 0.0
    syn = non = 0.0; used = 0
    for order in itertools.permutations(differing):
        current = first; s = n = 0; blocked = False
        for i in order:
            nxt = current[:i] + second[i] + current[i + 1:]
            if CODE[nxt] == "*": blocked = True; break
            if CODE[current] == CODE[nxt]: s += 1
            else: n += 1
            current = nxt
        if not blocked: syn += s; non += n; used += 1
    return (syn / used, non / used) if used else (0.0, 0.0)


@P.task(3, "The Jukes-Cantor correction. An observed difference of p per site understates the evolution that happened, because a site can change twice and land back where it started. Under a model where every base changes to every other at the same rate, "
           "the expected number of changes per site is -3/4 log(1 - 4p/3). Return that, or nan when p is at or above 3/4, where the formula breaks down because the sequences are no more alike than two random ones.",
        "One line, with a guard.",
        cases(lambda p: jukes_cantor(p), lambda: [(0.0,), (0.01,), (0.1,), (0.3,), (0.6,), (0.8,)], label=lambda a: f"p = {a[0]:g}",
              same=lambda a, b: (a != a and b != b) or close(a, b, 0.01)))
def jukes_cantor(p):
    p = float(p)
    if p >= 0.75: return float("nan")
    return float(-0.75 * np.log(1 - 4 * p / 3))


@P.task(6, "Put it together: Nei and Gojobori's estimator. Walk the two sequences codon by codon, skipping any pair where either codon holds a character outside ACGT or is a stop. Add up the sites, averaging each codon's counts between the two sequences, "
           "and add up the differences. Then pS = Sd/S and pN = Nd/N, each corrected by Jukes-Cantor, and omega = dN/dS. Return (dN, dS, omega). Omega below 1 means amino acid changes are being removed by selection, near 1 means they are passing freely, above 1 means they are being favoured.",
        "Two running totals for sites and two for differences, then three divisions.",
        cases(lambda a, b: dn_ds(a, b), lambda: [simulate(400, 0.3, 0.1, 1), simulate(400, 1.0, 0.1, 2), simulate(300, 0.05, 0.15, 3)],
              label=lambda a: f"{len(a[0]) // 3} codons", **SOFT))
def dn_ds(first, second):
    S = N = Sd = Nd = 0.0
    for i in range(0, min(len(first), len(second)), 3):
        a, b = first[i:i + 3], second[i:i + 3]
        if a not in SENSE or b not in SENSE: continue
        sa, na = codon_sites(a); sb, nb = codon_sites(b)
        S += (sa + sb) / 2; N += (na + nb) / 2
        x, y = codon_differences(a, b); Sd += x; Nd += y
    if S == 0 or N == 0: return float("nan"), float("nan"), float("nan")
    dS = jukes_cantor(Sd / S); dN = jukes_cantor(Nd / N)
    return dN, dS, (dN / dS if dS and dS == dS and dS > 0 else float("nan"))


@P.task(5, "Date the ancestor from the sampling times. Two sequences sampled at times t_i and t_j have both been evolving since their common ancestor at time T, so their expected divergence is rate * (t_i + t_j - 2T). "
           "Regress every pairwise distance on (t_i + t_j) by least squares and return (rate, tmrca, r_squared): the slope is the rate, and the intercept is -2 * rate * T, so T is -intercept / (2 * slope). "
           "This needs no tree. It assumes one rate everywhere, which is the molecular clock hypothesis, and the pairs are not independent, so the usual p-value is too small.",
        "scipy.stats.linregress on the upper triangle of the distance matrix.",
        cases(lambda d, t: pairwise_clock(d, t), lambda: [(_clock_case(0)), (_clock_case(1))], label=lambda a: f"{len(a[1])} samples", **SOFT))
def pairwise_clock(distances, times):
    d = np.asarray(distances, float); t = np.asarray(times, float)
    iu = np.triu_indices(len(t), 1)
    fit = stats.linregress(t[iu[0]] + t[iu[1]], d[iu])
    return float(fit.slope), float(-fit.intercept / (2 * fit.slope)), float(fit.rvalue ** 2)


def _clock_case(seed, n=12, rate=1e-3, root=2013.0):
    r = np.random.default_rng(seed)
    t = np.sort(root + 0.5 + r.random(n) * 3)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = max(0.0, rate * (t[i] + t[j] - 2 * root) + r.normal(scale=2e-4))
    return d, t


@P.task(3, "The distance matrix: the share of positions at which two sequences differ, for every pair. Return a square array with zeros on the diagonal. Only positions where both sequences have a base in ACGT count.",
        "A double loop is fine at this size; compare as integer arrays for speed.",
        cases(lambda s: [list(row) for row in distance_matrix(s)], lambda: [([simulate(200, 0.3, 0.05, k)[1] for k in range(5)],), ([simulate(150, 1.0, 0.1, k)[1] for k in range(4)],)],
              label=lambda a: f"{len(a[0])} sequences", **SOFT))
def distance_matrix(sequences):
    arrays = [np.frombuffer(s.encode(), dtype=np.uint8) for s in sequences]
    n = len(arrays); out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            usable = np.isin(arrays[i], list(b"ACGT")) & np.isin(arrays[j], list(b"ACGT"))
            out[i, j] = out[j, i] = float((arrays[i][usable] != arrays[j][usable]).mean())
    return out


def _cache(name):
    folder = data.DATA_DIR / "evo"; folder.mkdir(parents=True, exist_ok=True); return folder / name


def pooled_selection(pairs=40, window=None, seed=0):
    """dN/dS pooled over a sample of genome pairs, either across the whole polyprotein or in windows of `window` codons.
    Pooling the counts before the ratio is steadier than averaging ratios, since a pair with no synonymous differences has no ratio at all."""
    path = _cache(f"selection_{pairs}_{window}.csv")
    if path.exists(): return pd.read_csv(path)
    coding, meta = load_zika(); names = list(coding)
    r = np.random.default_rng(seed)
    chosen = [(names[i], names[j]) for i, j in zip(*np.triu_indices(len(names), 1))]
    r.shuffle(chosen); chosen = chosen[:pairs]
    length = len(coding[names[0]])
    edges = [(0, length)] if window is None else [(s, min(s + window * 3, length)) for s in range(0, length, window * 3)]
    rows = []
    for lo, hi in edges:
        S = N = Sd = Nd = 0.0
        for a, b in chosen:
            x, y = coding[a][lo:hi], coding[b][lo:hi]
            for i in range(0, hi - lo, 3):
                c1, c2 = x[i:i + 3], y[i:i + 3]
                if c1 not in SENSE or c2 not in SENSE: continue
                s1, n1 = codon_sites(c1); s2, n2 = codon_sites(c2)
                S += (s1 + s2) / 2; N += (n1 + n2) / 2
                u, v = codon_differences(c1, c2); Sd += u; Nd += v
        dS, dN = jukes_cantor(Sd / S), jukes_cantor(Nd / N)
        rows.append(dict(start_codon=lo // 3, end_codon=hi // 3, S=S, N=N, Sd=Sd, Nd=Nd, dS=dS, dN=dN,
                         omega=dN / dS if dS > 0 else np.nan))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out


def clock_bootstrap(draws=200, seed=0):
    """The clock refitted on resamples of the genomes, not of the pairs, since a genome appears in many pairs and resampling pairs would understate the uncertainty.
    Returns a table with one row per resample."""
    path = _cache(f"clock_bootstrap_{draws}.csv")
    if path.exists(): return pd.read_csv(path)
    coding, meta = load_zika(); names = list(coding)
    D = distance_matrix([coding[k] for k in names])
    years = meta.set_index("strain").loc[names, "year"].to_numpy()
    rows = []
    for b in range(draws):
        idx = np.random.default_rng(seed + b).choice(len(names), len(names), replace=True)
        if len(np.unique(years[idx])) < 4: continue
        rate, tmrca, r2 = pairwise_clock(D[np.ix_(idx, idx)], years[idx])
        rows.append(dict(draw=b, rate=rate, tmrca=tmrca, r2=r2))
    out = pd.DataFrame(rows); out.to_csv(path, index=False); return out
