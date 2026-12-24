"""A06: genome rearrangements."""
import random
from collections import defaultdict

from .. import data, io
from .core import cases, project

P = project("A06", "Measure how far two genomes have been shuffled",
            "Count breakpoints in a signed permutation, compute the 2-break distance between two genomes, and find the shared words that reveal blocks of conserved order, "
            "on two real Zika virus genomes.", "A06_rearrangements")


def _permutation(n, seed, reversals=4):
    r = random.Random(seed); p = list(range(1, n + 1))
    for _ in range(reversals):
        i, j = sorted(r.sample(range(n + 1), 2)); p[i:j] = [-x for x in reversed(p[i:j])]
    return p


def _break_cases(): return [([3, 4, 5, -12, -8, -7, -6, 1, 2, 10, 9, -11, 13, 14],), ([1, 2, 3],), ([-3, -2, -1],), ([-1],)] + [(_permutation(n, n),) for n in (10, 60, 500)]


@P.task(3, "`permutation` is a list of the numbers 1 to n in some order, each with a sign. Put 0 in front and n + 1 behind. Return the number of neighbouring pairs (a, b) for which b is not a + 1.",
        "One line: compare each element with the one before it.", cases(lambda *a: breakpoints(*a), _break_cases, same=lambda a, b: a == b, label=lambda a: f"a permutation of {len(a[0])} blocks"))
def breakpoints(permutation):
    p = [0] + list(permutation) + [len(permutation) + 1]; return sum(b - a != 1 for a, b in zip(p, p[1:]))


def _genome(n, chromosomes, seed):
    r = random.Random(seed); blocks = [b if r.random() < 0.5 else -b for b in r.sample(range(1, n + 1), n)]; cuts = sorted(r.sample(range(1, n), chromosomes - 1))
    return [blocks[i:j] for i, j in zip([0] + cuts, cuts + [n])]


def _distance_cases():
    return [([[1, 2, 3, 4, 5, 6]], [[1, -3, -6, -5], [2, -4]]), ([[1, 2, 3]], [[1, 2, 3]]), ([[1, 2, 3]], [[-3, -2, -1]]), ([[1], [2]], [[1, 2]]),
            (_genome(12, 2, 1), _genome(12, 3, 2)), (_genome(200, 5, 3), _genome(200, 4, 4)), (_genome(3000, 20, 5), _genome(3000, 23, 6))]


@P.task(6, "A genome is a list of circular chromosomes, each a list of signed block numbers; both genomes hold the blocks 1 to n. Return the 2-break distance: n minus the number of cycles in their breakpoint graph.",
        "Give block b a tail node 2b−1 and a head node 2b (swapped if the sign is negative). Each genome joins the end of every block to the start of the next around its ring. "
        "Every node then has one edge from each genome: follow them alternately and count the cycles.",
        cases(lambda *a: two_break_distance(*a), _distance_cases, same=lambda a, b: a == b, label=lambda a: f"{sum(map(len, a[0]))} blocks in {len(a[0])} and {len(a[1])} chromosomes"))
def two_break_distance(p, q):
    def partners(genome):
        other = {}
        for chromosome in genome:
            for a, b in zip(chromosome, chromosome[1:] + chromosome[:1]):
                x = 2 * a if a > 0 else -2 * a - 1; y = 2 * b - 1 if b > 0 else -2 * b; other[x] = y; other[y] = x
        return other
    red, blue = partners(p), partners(q); seen, cycles = set(), 0
    for start in red:
        if start in seen: continue
        cycles += 1; node = start
        while node not in seen: seen.add(node); seen.add(red[node]); node = blue[red[node]]
    return sum(map(len, p)) - cycles


def zika_pair(n=4000):
    z = [v.upper() for v in io.read_fasta(data.fetch("zika_genomes")).values()]; return z[0][:n], z[-1][:n]


def _shared_cases():
    r = random.Random(7); s = "".join(r.choice("ACGT") for _ in range(400)); rc = s[100:200].translate(str.maketrans("ACGT", "TGCA"))[::-1]
    return [(3, "AAACTCATC", "TTTCAAATC"), (2, "ACGT", "ACGT"), (10, s, s[250:] + rc + s[:100]), (12, *zika_pair())]


@P.task(5, "Return the sorted list of all pairs (i, j) such that the k letters of `a` starting at i (0-based) equal the k letters of `b` starting at j, or equal their reverse complement. "
           "Plotted as dots, these pairs show blocks of shared order. The last case is the first 4,000 letters of two Zika genomes with k = 12.",
        "Index the words of a in a dictionary from word to positions, then look up every word of b and its reverse complement. Use a set, so that a word equal to its own reverse complement gives one pair.",
        cases(lambda *a: shared_kmers(*a), _shared_cases, same=lambda a, b: sorted(map(tuple, a)) == sorted(map(tuple, b)), label=lambda a: f"k = {a[0]}, {len(a[1]):,} and {len(a[2]):,} letters"))
def shared_kmers(k, a, b):
    where = defaultdict(list); complement = str.maketrans("ACGT", "TGCA"); pairs = set()
    for i in range(len(a) - k + 1): where[a[i:i + k]].append(i)
    for j in range(len(b) - k + 1):
        word = b[j:j + k]
        for w in (word, word.translate(complement)[::-1]): pairs.update((i, j) for i in where.get(w, ()))
    return sorted(pairs)
