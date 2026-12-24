"""A04: read a cyclic peptide from its mass spectrum."""
import random
from collections import Counter

from .core import cases, project

P = project("A04", "Sequence a cyclic peptide from its spectrum",
            "A cyclic peptide breaks into every run of neighbouring amino acids. From the masses of the pieces, with some missing and some false, recover the order of the amino acids.", "A04_peptide_sequencing")

MASSES = [57, 71, 87, 97, 99, 101, 103, 113, 114, 115, 128, 129, 131, 137, 147, 156, 163, 186]
TYROCIDINE = [99, 128, 113, 147, 97, 186, 147, 114, 128, 163]                    # tyrocidine B1: VKLFPWFNQY


def noisy_spectrum(peptide, seed, lose=0.1, add=0.1):
    """The ideal spectrum of a cyclic peptide with a share of the masses lost and as many false masses added."""
    r = random.Random(seed); ideal = cyclic_spectrum(peptide); kept = [m for m in ideal if m in (0, ideal[-1]) or r.random() > lose]
    return sorted(kept + [r.randrange(57, ideal[-1]) for _ in range(int(add * len(ideal)))])


def _peptides(): r = random.Random(0); return [([113, 128, 186],), ([57],), (TYROCIDINE,)] + [([r.choice(MASSES) for _ in range(n)],) for n in (2, 5, 12)]


@P.task(3, "`peptide` is a list of amino-acid masses in order around a ring. Return the sorted list of the masses of all its pieces: 0, every run of 1 to n−1 neighbouring amino acids (runs may wrap around the end), and the whole peptide.",
        "Prefix sums. A run that wraps around has mass total − (the run it leaves out).", cases(lambda *a: cyclic_spectrum(*a), _peptides))
def cyclic_spectrum(peptide):
    n = len(peptide); prefix = [0]
    for m in peptide: prefix.append(prefix[-1] + m)
    out = [0, prefix[-1]]
    for i in range(n):
        for j in range(i + 1, n + 1):
            if j - i < n: out.append(prefix[j] - prefix[i]); out += [prefix[-1] - (prefix[j] - prefix[i])] if i > 0 and j < n else []
    return sorted(out)


def _score_cases():
    r = random.Random(1); out = [(TYROCIDINE, noisy_spectrum(TYROCIDINE, 3)), ([57, 57], [0, 57, 114]), ([113, 128, 186], [0, 113, 113, 128, 186, 241, 299, 314, 427])]
    for n in (4, 8): p = [r.choice(MASSES) for _ in range(n)]; q = p[:]; r.shuffle(q); out.append((q, noisy_spectrum(p, n)))
    return out


@P.task(3, "Return the number of masses that the cyclic spectrum of `peptide` shares with `spectrum`, counting repeats: a mass that occurs twice in one and three times in the other counts twice.",
        "Count both as multisets and add up the smaller count of every mass.", cases(lambda *a: cyclic_score(*a), _score_cases, same=lambda a, b: a == b, label=lambda a: f"a peptide of {len(a[0])} and a spectrum of {len(a[1])} masses"))
def cyclic_score(peptide, spectrum):
    return sum((Counter(cyclic_spectrum(peptide)) & Counter(spectrum)).values())


def _sequencing_ok(fn):
    notes = []
    for peptide, seed in ((TYROCIDINE, 5), ([114, 128, 147, 99, 163, 113, 97, 129], 6)):
        spectrum = noisy_spectrum(peptide, seed); got = list(fn(list(spectrum), 300)); need = cyclic_score(peptide, spectrum)
        if sum(got) != spectrum[-1] or any(m not in MASSES for m in got): return 0.0, f"Return a list of amino-acid masses that add up to the largest mass in the spectrum ({spectrum[-1]}); got {got}."
        score = cyclic_score(got, spectrum); notes.append(f"{score} against {need} for the true peptide")
        if score < need - 2: return 0.0, f"For a peptide of {len(peptide)} amino acids your answer scores {score}; the true peptide scores {need}, and {need - 2} is needed."
    return 1.0, "Scores of your peptides: " + "; ".join(notes) + "."


@P.task(7, "`spectrum` is a sorted list of masses from a cyclic peptide, with about a tenth of the true masses missing and as many false ones added. Return the peptide (a list of masses from the 18 amino-acid masses) "
           "whose cyclic spectrum agrees best. `n` is the size of the leaderboard to keep. Graded on tyrocidine B1 (10 amino acids) and an 8-mer: your answer must score within 2 of the true peptide.",
        "Grow peptides one amino acid at a time. Score each as a linear peptide against the spectrum, keep the best n with ties, drop any heavier than the parent mass. When one reaches the parent mass, score it as a ring.",
        _sequencing_ok)
def leaderboard_sequencing(spectrum, n):
    have, parent = Counter(spectrum), spectrum[-1]

    def linear_score(p):
        prefix = [0]
        for m in p: prefix.append(prefix[-1] + m)
        pieces = Counter(prefix[j] - prefix[i] for i in range(len(p)) for j in range(i + 1, len(p) + 1)); pieces[0] += 1
        return sum((pieces & have).values())
    board, best, best_score = [[]], [], -1
    while board:
        grown = [p + [m] for p in board for m in MASSES]; board = []
        for p in grown:
            total = sum(p)
            if total == parent:
                score = cyclic_score(p, spectrum)
                if score > best_score: best, best_score = p, score
            elif total < parent: board.append(p)
        if len(board) > n:
            scored = sorted(((linear_score(p), p) for p in board), key=lambda x: -x[0]); cut = scored[n - 1][0]; board = [p for s, p in scored if s >= cut]
    return best
