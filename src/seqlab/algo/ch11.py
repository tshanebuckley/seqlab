"""Chapter 11: was T. rex just a big chicken? Reading peptides from mass spectra."""
import re

from .ch04 import MASS, MASSES
from .core import any_order, lines_of, num, problem, protein, rows, words

LETTER = {m: a for a, m in sorted(MASS.items(), reverse=True)}                        # one letter per mass: I for L, K for Q


def same_mass(s): return s.replace("L", "I").replace("Q", "K")
def _ideal(p):
    """Masses of all prefixes and suffixes."""
    m = [MASS[a] for a in p]; return sorted([sum(m[:i]) for i in range(1, len(m) + 1)] + [sum(m[i:]) for i in range(1, len(m))])


def _spectrum(r, n): return words(_ideal(protein(r, 3 + n)))


@problem("BA11A", "I", lambda es: "\n".join(f"{a}->{b}:{c}" for a, b, c in es), _spectrum, "Return the edges (a, b, amino acid) between masses of the spectrum, 0 included, that differ by the mass of an amino acid.",
         "For equal masses (I/L and K/Q) either letter is accepted.", "O(n²)", lambda a, b: any_order({(u, v, same_mass(c)) for u, v, c in a}, {(u, v, same_mass(c)) for u, v, c in b}))
def spectrum_graph(spectrum):
    s = [0, *spectrum]; return [(a, b, LETTER[b - a]) for a in s for b in s if b - a in LETTER]


@problem("BA11B", "I", str, _spectrum, "The spectrum holds the masses of all prefixes and suffixes of a peptide and nothing else. Return such a peptide.",
         "Follow every path from 0 to the largest mass in the graph of BA11A, and test the ideal spectrum of each.", "exponential at worst", valid=lambda a, x, ref: _ideal(x) == sorted(a[0]))
def decode_ideal_spectrum(spectrum):
    s = sorted(spectrum); nodes = set(s); stack = [(0, "")]
    while stack:
        at, peptide = stack.pop()
        if at == s[-1] and _ideal(peptide) == s: return peptide
        stack += [(at + m, peptide + a) for m, a in LETTER.items() if at + m in nodes]


@problem("BA11C", "s", words, lambda r, n: protein(r, 2 + n), "Return the peptide vector: as long as the total mass, with 1 at the mass of every prefix and 0 elsewhere.", "Each amino acid of mass m adds m - 1 zeros and a one.", "O(mass)")
def peptide_vector(peptide):
    return [v for a in peptide for v in [0] * (MASS[a] - 1) + [1]]


@problem("BA11D", "I", str, lambda r, n: words(peptide_vector(protein(r, 2 + n))), "The inverse of BA11C.", "Gaps between ones are masses.", "O(mass)", lambda a, b: same_mass(a) == same_mass(b))
def vector_to_peptide(vector):
    ones = [0] + [i for i, v in enumerate(vector, 1) if v]; return "".join(LETTER[b - a] for a, b in zip(ones, ones[1:]))


def _vector(r, peptide, noise=6): return [r.randint(5, 12) if v else r.randint(-noise, 3) for v in peptide_vector(peptide)]
def score(peptide, vector):
    """Sum of the spectral vector at the prefix masses. None if the total mass is wrong."""
    at, total = 0, 0
    for a in peptide:
        at += MASS[a]
        if at > len(vector): return None
        total += vector[at - 1]
    return total if at == len(vector) else None


@problem("BA11E", "I", str, lambda r, n: words(_vector(r, protein(r, 2 + n))), "Return a peptide with the highest score: the sum of `vector` at its prefix masses. The total mass must equal len(vector).",
         "Longest path in a DAG. Node i has weight vector[i - 1], and edges are amino acid masses.", "O(18 · mass)", valid=lambda a, x, ref: score(x, a[0]) is not None and score(x, a[0]) == score(ref, a[0]))
def sequence_peptide(vector):
    best, back = {0: 0}, {}
    for i, v in enumerate(vector, 1):
        options = [(best[i - m], m) for m in MASSES if i - m in best]
        if options: b, back[i] = max(options); best[i] = b + v
    i, out = len(vector), ""
    while i: out = LETTER[back[i]] + out; i -= back[i]
    return out


def _proteome(r, n): p = protein(r, 30 * n); i = r.randrange(len(p) - 4); return p, p[i:i + 4]


@problem("BA11F", "I s", str, lambda r, n: (lambda p, q: f"{words(_vector(r, q))}\n{p}")(*_proteome(r, n)), "Return the piece of `proteome` with the right total mass and the highest score.",
         "Two pointers: move the right end while the mass is too small, the left end while it is too large.", "O(proteome · length)", valid=lambda a, x, ref: (x == ref) or (x in a[1] and score(x, a[0]) == score(ref, a[0]) is not None))
def identify_peptide(vector, proteome):
    best, top, left, mass = "", None, 0, 0
    for right, a in enumerate(proteome):
        mass += MASS[a]
        while mass > len(vector): mass -= MASS[proteome[left]]; left += 1
        if mass == len(vector):
            p = proteome[left:right + 1]; s = score(p, vector)
            if top is None or s > top: best, top = p, s
    return best


def _search(r, n):
    p = protein(r, 30 * n); vs = []
    for _ in range(2 + n): i = r.randrange(len(p) - 4); vs.append(words(_vector(r, p[i:i + 4])))
    return "\n".join(vs) + f"\n{p}\n25"


def _read_search(text): *vs, p, t = lines_of(text); return [[int(x) for x in v.split()] for v in vs], p, int(t)


@problem("BA11G", _read_search, rows, _search, "Identify a peptide for each spectral vector, and keep those with a score of at least `threshold`. Return each peptide once.",
         "BA11F in a loop, plus a threshold.", "O(spectra · proteome · length)", lambda a, b: any_order(set(a), set(b)))
def search_spectra(vectors, proteome, threshold):
    found = {p for v in vectors if (p := identify_peptide(v, proteome)) and score(p, v) >= threshold}
    return sorted(found)


def _dictionary(vector, threshold, max_score, weight, exact=False):
    """table[i][t]: total weight of peptides with mass i and score t.

    The book's table only has columns 0 … max_score, so a peptide whose running score leaves that range on the way is
    dropped. Rosalind expects that. `exact=True` keeps every peptide, which is what a probability needs."""
    table = [{0: 1}]
    for i, v in enumerate(vector, 1):
        row = {}
        for m in MASS.values():                                                      # all 20 letters: I and L count separately
            if i >= m:
                for t, w in table[i - m].items():
                    if exact or 0 <= t + v <= max_score: row[t + v] = row.get(t + v, 0) + w * weight
        table.append(row)
    return sum(w for t, w in table[-1].items() if t >= threshold)


def exact_dictionary_probability(vector, threshold):
    """Chance that a random peptide of the right mass scores at least `threshold`, with no peptide left out."""
    return _dictionary(vector, threshold, None, 1 / 20, exact=True)


def _dict_set(r, n): v = [r.randint(-6, 8) for _ in range(r.randint(130, 180 + 60 * n))]; return f"{words(v)}\n{r.randint(1, 6)}\n40"


@problem("BA11H", "I i i", num, _dict_set, "Count the peptides of the right mass that score at least `threshold`, using the book's table with score columns 0 … `max_score`: a peptide whose running score leaves that range is not counted.",
         "Knapsack counting: add the score as a second dimension. Rosalind follows the table, so drop any partial score outside 0 … max_score. The true dictionary is a little larger.", "O(20 · mass · max_score)")
def spectral_dictionary_size(vector, threshold, max_score):
    return _dictionary(vector, threshold, max_score, 1)


@problem("BA11I", "I i i", num, _dict_set, "Return the probability that a random peptide, one amino acid in 20 at each position, falls into the dictionary of BA11H.",
         "The same table, with 1/20 for every amino acid added.", "O(20 · mass · max_score)", lambda a, b: close_relative(a, b))
def spectral_dictionary_probability(vector, threshold, max_score):
    return _dictionary(vector, threshold, max_score, 1 / 20)


def close_relative(a, b): return abs(a - b) <= 2e-3 * abs(b)


def modified_score(modified, vector, k, peptide):
    """Check and score a string such as `AC(+3)D`."""
    parts = re.findall(r"([A-Z])(?:\(([+-]\d+)\))?", modified)
    if "".join(a for a, _ in parts) != peptide or sum(bool(d) for _, d in parts) > k: return None
    at = total = 0
    for a, d in parts:
        at += MASS[a] + int(d or 0)
        if not 1 <= at <= len(vector): return None
        total += vector[at - 1]
    return total if at == len(vector) else None


def _modified(r, n):
    p = protein(r, 3 + min(n, 2)); v = _vector(r, p); i = r.randint(20, 40); return f"{p}\n{words(v[:i] + [r.randint(-6, 3) for _ in range(r.randint(3, 15))] + v[i:])}\n{r.randint(1, 2)}"


@problem("BA11J", "s I i", str, _modified, "Up to `k` amino acids of `peptide` may have a changed mass. Return the variant with the best score, written like `AC(+3)D(-7)`, or None if no variant fits.",
         "Three dimensions: amino acids used, mass reached, modifications spent. A modified step may come from any smaller mass, so keep a running maximum.", "O(length · mass · k)",
         valid=lambda a, x, ref: modified_score(x, a[1], a[2], a[0]) is not None and modified_score(x, a[1], a[2], a[0]) == modified_score(ref, a[1], a[2], a[0]))
def align_modified(peptide, vector, k):
    low, n = float("-inf"), len(vector); value = [0] + list(vector); layer = [[0] + [low] * n if t == 0 else [low] * (n + 1) for t in range(k + 1)]; back = []
    for a in peptide:
        new, came = [[low] * (n + 1) for _ in range(k + 1)], [[None] * (n + 1) for _ in range(k + 1)]
        for t in range(k + 1):
            best, where = low, None                                                  # best earlier mass with one modification fewer
            for j in range(1, n + 1):
                if t and layer[t - 1][j - 1] > best: best, where = layer[t - 1][j - 1], j - 1
                plain = layer[t][j - MASS[a]] if j >= MASS[a] else low
                if max(plain, best) > low: new[t][j], came[t][j] = value[j] + max(plain, best), (j - MASS[a], t) if plain >= best else (where, t - 1)
        layer = new; back.append(came)
    t = max(range(k + 1), key=lambda t: layer[t][n])
    if layer[t][n] == low: return None                                           # no path: the peptide cannot fit this spectrum with k modifications
    j, out = n, ""
    for a, came in zip(reversed(peptide), reversed(back)):
        i, s = came[t][j]; shift = j - i - MASS[a]; out = a + (f"({shift:+d})" if shift else "") + out; j, t = i, s
    return out
