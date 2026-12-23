"""Chapter 4: how do we sequence antibiotics? Brute force, tamed."""
from collections import Counter

from .ch01 import reverse_complement
from .core import AMINO, any_order, dna, num, problem, protein, rows, words

MASS = dict(G=57, A=71, S=87, P=97, V=99, T=101, C=103, I=113, L=113, N=114, D=115, K=128, Q=128, E=129, M=131, H=137, F=147, R=156, Y=163, W=186)
MASSES = sorted(set(MASS.values()))                     # 18 values: I = L and K = Q
CODONS = dict(zip((a + b + c for a in "UCAG" for b in "UCAG" for c in "UCAG"), "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"))


def _rna(r, n): return "".join(r.choice([c for c, a in CODONS.items() if a != "*"]) for _ in range(6 * n)) + "UAA"


@problem("BA4A", "s", str, _rna, "Translate an RNA string into amino acids, up to the first stop codon.", "Step through in threes with a dictionary of 64 codons.", "O(n)")
def translate(rna):
    out = ""
    for i in range(0, len(rna) - 2, 3):
        aa = CODONS[rna[i:i + 3]]
        if aa == "*": break
        out += aa
    return out


def _encode(r, n):
    s = dna(r, 200 * n); i = r.randrange(len(s) - 6); return s + "\n" + translate(s[i:i + 6].replace("T", "U")).ljust(2, "K")[:2]


@problem("BA4B", "s s", rows, _encode, "Return every substring of `dna` that encodes `peptide`, on either strand.",
         "Each window of 3 · len(peptide) bases can be read in two ways: as it is, or as its reverse complement.", "O(n · len(peptide))", any_order)
def encoding_substrings(dna, peptide):
    k = 3 * len(peptide); reads = lambda s: "".join(CODONS[s[i:i + 3].replace("T", "U")] for i in range(0, k, 3))
    return [w for i in range(len(dna) - k + 1) if peptide in (reads(w := dna[i:i + k]), reads(reverse_complement(w)))]


def masses_of(peptide):
    """Accept letters or a list of integer masses."""
    return [MASS[a] for a in peptide] if isinstance(peptide, str) else list(peptide)


@problem("BA4C", "s", words, lambda r, n: protein(r, 2 + 2 * n), "Return the sorted masses of all subpeptides of a cyclic peptide, including 0 and the whole.",
         "Prefix sums give each inner piece. A piece that wraps round has the total mass minus the piece it leaves out.", "O(n²)")
def cyclic_spectrum(peptide):
    m = masses_of(peptide); pre = [0]
    for x in m: pre.append(pre[-1] + x)
    out = [0, pre[-1]] if m else [0]
    for i in range(len(m)):
        for j in range(i + 1, len(m) + 1):
            if j - i < len(m):
                out.append(pre[j] - pre[i])
                if i > 0 and j < len(m): out.append(pre[-1] - pre[j] + pre[i])
    return sorted(out)


@problem("BA4D", "i", num, lambda r, n: str(r.randint(200, 500 * n)), "Count the linear peptides with total mass `m`. I/L and K/Q share a mass and count once.",
         "The last amino acid has some mass a, and the rest weighs m - a.", "O(18 m)")
def count_peptides(m):
    ways = [1] + [0] * m
    for i in range(1, m + 1): ways[i] = sum(ways[i - a] for a in MASSES if a <= i)
    return ways[m]


def dashes(m): return "-".join(map(str, m))
def many(ps): return " ".join(map(dashes, ps))


@problem("BA4E", "I", many, lambda r, n: words(cyclic_spectrum(protein(r, min(3 + n // 2, 6)))), "Return all peptides, as lists of masses, whose cyclic spectrum equals `spectrum`.",
         "Branch and bound: grow peptides by one mass, and drop any whose linear spectrum is not contained in the given one.", "fast in practice, exponential at worst", any_order)
def cyclopeptide_sequencing(spectrum):
    have = Counter(spectrum); total = max(spectrum); usable = [a for a in MASSES if a in have]; grow, found = [[]], []
    while grow:
        grow = [p + [a] for p in grow for a in usable]
        found += [p for p in grow if sum(p) == total and cyclic_spectrum(p) == sorted(spectrum)]
        grow = [p for p in grow if sum(p) < total and not Counter(linear_spectrum(p)) - have]
    return found


def shared(a, b): return sum((Counter(a) & Counter(b)).values())


def _noisy(r, p, cyclic=True):
    s = [x for x in (cyclic_spectrum if cyclic else linear_spectrum)(p) if x == 0 or r.random() > 0.1]; t = sum(masses_of(p))
    return sorted(set([0, t]) | set(s) | {r.randint(57, t) for _ in range(max(1, len(s) // 10))}) if len(set(s)) == len(s) else sorted(s + ([t] if t not in s else []))


@problem("BA4F", "s I", num, lambda r, n: (lambda p: p + "\n" + words(_noisy(r, p)))(protein(r, 3 + n)), "Count the masses shared by the cyclic spectrum of `peptide` and `spectrum`, with multiplicity.",
         "A Counter intersection handles repeated masses.", "O(n²)")
def cyclic_score(peptide, spectrum):
    return shared(cyclic_spectrum(peptide), spectrum)


def _leader(args, x, ref):
    spectrum = args[-1]; return sum(x) == max(spectrum) and set(x) <= set(range(57, 201)) and cyclic_score(x, spectrum) >= cyclic_score(ref, spectrum)


def _leaderboard(spectrum, N, alphabet):
    total, board, leader, top = max(spectrum), [[]], [], 0
    while board:
        board = [p + [a] for p in board for a in alphabet if sum(p) + a <= total]
        for p in board:
            if sum(p) == total and (s := cyclic_score(p, spectrum)) > top: leader, top = p, s
        board = trim(board, spectrum, N)
    return leader


@problem("BA4G", "i I", dashes, lambda r, n: f"{20 + 10 * n}\n{words(_noisy(r, protein(r, min(4 + n // 2, 8))))}",
         "The spectrum now has errors. Grow a leaderboard, keep the best `N` (with ties) each round, and return the best peptide of the full mass as a list of masses.",
         "Compare unfinished peptides by their linear score, finished ones by their cyclic score.", "O(rounds · 18 N · n²)", valid=_leader)
def leaderboard_sequencing(N, spectrum):
    return _leaderboard(spectrum, N, MASSES)


@problem("BA4H", "I", words, lambda r, n: words(cyclic_spectrum(protein(r, 2 + n))), "Return all positive differences between two masses of the spectrum, most frequent first.",
         "Real amino acid masses turn up again and again among the differences.", "O(n²)", any_order)
def convolution(spectrum):
    diffs = Counter(a - b for a in spectrum for b in spectrum if a > b)
    return [d for d, c in sorted(diffs.items(), key=lambda x: (-x[1], x[0])) for _ in range(c)]


@problem("BA4I", "i i I", dashes, lambda r, n: f"{10 + n}\n{20 + 10 * n}\n{words(_noisy(r, protein(r, min(4 + n // 2, 8))))}",
         "As BA4G, but take the alphabet from the spectrum itself: the `M` most frequent differences between 57 and 200, with ties.",
         "This finds amino acids outside the usual twenty.", "as BA4G, with a smaller alphabet", valid=_leader)
def convolution_sequencing(M, N, spectrum):
    ranked = Counter(d for d in convolution(sorted(spectrum)) if 57 <= d <= 200).most_common()
    least = ranked[min(M, len(ranked)) - 1][1]
    return _leaderboard(spectrum, N, [d for d, c in ranked if c >= least])


@problem("BA4J", "s", words, lambda r, n: protein(r, 2 + 2 * n), "Return the sorted masses of all subpeptides of a linear peptide, including 0.",
         "Differences between prefix sums.", "O(n²)")
def linear_spectrum(peptide):
    pre = [0]
    for x in masses_of(peptide): pre.append(pre[-1] + x)
    return sorted([0] + [pre[j] - pre[i] for i in range(len(pre)) for j in range(i + 1, len(pre))])


@problem("BA4K", "s I", num, lambda r, n: (lambda p: p + "\n" + words(_noisy(r, p, False)))(protein(r, 3 + n)), "As BA4F, for a linear peptide.", "Swap the spectrum function.", "O(n²)")
def linear_score(peptide, spectrum):
    return shared(linear_spectrum(peptide), spectrum)


@problem("BA4L", "W I i", words, lambda r, n: (lambda ps: " ".join(ps) + "\n" + words(_noisy(r, ps[0], False)) + f"\n{r.randint(2, 4)}")([protein(r, 4) for _ in range(6 + 2 * n)]),
         "Return the `N` peptides with the best linear score, and all that tie with the last of them.", "Find the N-th best score, then filter.", "O(size · n²)", any_order)
def trim_leaderboard(board, spectrum, N):
    return trim(board, spectrum, N)


def trim(board, spectrum, N):
    if len(board) <= N: return board
    scores = [linear_score(p, spectrum) for p in board]; cut = sorted(scores, reverse=True)[N - 1]
    return [p for p, s in zip(board, scores) if s >= cut]


def _turnpike(r, n):
    x = sorted(r.sample(range(1, 40 * n), 3 + n)); x = [0] + x; return words(sorted(a - b for a in x for b in x))


def differences(points): return sorted(a - b for a in points for b in points)


@problem("BA4M", "I", words, _turnpike, "`distances` lists all pairwise differences of some points, negative ones included. Return such points, starting at 0.",
         "The largest unexplained distance must lead from a new point to one of the two ends. Try both, and step back when stuck.", "O(n²) typical, exponential at worst",
         valid=lambda a, x, ref: differences(x) == sorted(a[0]))
def turnpike(distances):
    left = Counter(d for d in distances if d > 0); width = max(left); left[width] -= 1; points = {0, width}

    def place():
        left_now = +left
        if not left_now: return True
        far = max(left_now)
        for p in {far, width - far}:                                              # measured from the left end, or from the right end
            need = Counter(abs(p - q) for q in points)
            if not need - left_now:
                left.subtract(need); points.add(p)
                if place(): return True
                left.update(need); points.remove(p)
        return False
    place()
    return sorted(points)
