"""Chapter 6: are there fragile regions in the human genome? Rearrangements."""
import re
from collections import defaultdict

from .ch01 import reverse_complement
from .core import any_order, dna, lines_of, num, problem


def signed(p): return "(" + " ".join(f"{x:+d}" for x in p) + ")"
def genome_text(g): return "".join(map(signed, g))
def edge_text(es): return ", ".join(f"({a}, {b})" for a, b in es)
def read_chromosome(text): return ([int(x) for x in text.strip().strip("()").split()],)
def read_genome(line): return [[int(x) for x in c.split()] for c in re.findall(r"\(([^)]*)\)", line)]
def read_edges(line): return [tuple(int(x) for x in c.split(",")) for c in re.findall(r"\(([^)]*)\)", line)]
def _genomes(text): return tuple(read_genome(l) for l in lines_of(text))


def _perm(r, n): p = list(range(1, n + 1)); r.shuffle(p); return [x * r.choice((1, -1)) for x in p]
def _genome(r, n):
    p = _perm(r, 3 + 2 * n); c = r.randrange(1, len(p)); return [p[:c], p[c:]]


@problem("BA6A", read_chromosome, lambda ps: "\n".join(map(signed, ps)), lambda r, n: signed(_perm(r, 3 + 2 * n)),
         "Sort a signed permutation by putting 1, 2, 3, … into place one after the other. Return the permutation after every reversal. A sign flip in place counts as one.",
         "Reverse the stretch from position k to the element ±k and flip all its signs. If k ends up negative, flip it alone.", "O(n²)")
def greedy_sorting(p):
    p, steps = list(p), []
    for k in range(1, len(p) + 1):
        if abs(p[k - 1]) != k:
            i = next(i for i, x in enumerate(p) if abs(x) == k); p[k - 1:i + 1] = [-x for x in reversed(p[k - 1:i + 1])]; steps.append(list(p))
        if p[k - 1] == -k: p[k - 1] = k; steps.append(list(p))
    return steps


@problem("BA6B", read_chromosome, num, lambda r, n: signed(_perm(r, 6 * n)), "Count the breakpoints: neighbours (a, b) with b - a ≠ 1, after adding 0 in front and n + 1 behind.",
         "zip the padded list with itself shifted by one.", "O(n)")
def breakpoints(p):
    q = [0, *p, len(p) + 1]; return sum(b - a != 1 for a, b in zip(q, q[1:]))


@problem("BA6C", _genomes, num, lambda r, n: genome_text(_genome(r, n)) + "\n" + genome_text(_genome(r, n)),
         "Return the 2-break distance between two genomes of circular chromosomes.", "Overlay the coloured edges of both genomes. Distance = blocks - cycles.", "O(n)")
def two_break_distance(P, Q):
    return sum(map(len, P)) - len(alternating_cycles(colored_edges(P), colored_edges(Q)))


def partners(edges):
    d = {}
    for a, b in edges: d[a], d[b] = b, a
    return d


def alternating_cycles(red, blue):
    """Follow a red edge, then a blue edge, until the walk closes."""
    red, blue, left, out = partners(red), partners(blue), set(partners(red)), []
    while left:
        start = node = min(left); cycle = []
        while not cycle or node != start:
            cycle += [node, red[node]]; node = blue[red[node]]
        left -= set(cycle); out.append(cycle)
    return out


def canonical(genome):
    """One name for a genome, whatever the starting block, direction and order of its circular chromosomes."""
    turn = lambda c: min(tuple(d[i:] + d[:i]) for d in (list(c), [-x for x in reversed(c)]) for i in range(len(d)))
    return sorted(map(turn, genome))


@problem("BA6D", _genomes, lambda gs: "\n".join(map(genome_text, gs)), lambda r, n: genome_text(_genome(r, n)) + "\n" + genome_text(_genome(r, n)),
         "Return the list of genomes on a shortest path of 2-breaks from `P` to `Q`, both included.",
         "Take a blue edge that is not yet in the red graph. One 2-break creates it and closes a trivial cycle.", "O(n²)",
         valid=lambda a, x, ref: canonical(x[0]) == canonical(a[0]) and canonical(x[-1]) == canonical(a[1]) and len(x) == len(ref) and all(two_break_distance(g, h) == 1 for g, h in zip(x, x[1:])))
def shortest_rearrangement(P, Q):
    genomes, red = [P], colored_edges(P)
    for a, b in colored_edges(Q):
        to = partners(red)
        if to[a] != b:                                                             # red edges (a, to[a]) and (b, to[b]) become (a, b) and (to[a], to[b])
            red = two_break_on_edges(red, a, to[a], b, to[b]); genomes.append(graph_to_genome(red))
    return genomes


@problem("BA6E", "i s s", lambda ps: "\n".join(f"({a}, {b})" for a, b in ps), lambda r, n: f"3\n{dna(r, 12 * n)}\n{dna(r, 12 * n)}",
         "Return all pairs (x, y) where the `k`-long word at `a[x:]` equals the one at `b[y:]` or its reverse complement.",
         "Store the positions of b's words in a dictionary. Look up each word of a twice, but report a palindromic word once.", "O(n + pairs)", any_order)
def shared_kmers(k, a, b):
    at = defaultdict(list)
    for j in range(len(b) - k + 1): at[b[j:j + k]].append(j)
    return [(i, j) for i in range(len(a) - k + 1) for w in {a[i:i + k], reverse_complement(a[i:i + k])} for j in at.get(w, [])]


@problem("BA6F", read_chromosome, lambda ns: "(" + " ".join(map(str, ns)) + ")", lambda r, n: signed(_perm(r, 4 * n)), "Write each block x as its two ends: 2x-1, 2x if it points forward, 2x, 2x-1 if it points backward.",
         "The tail of block x is node 2x-1, the head is 2x.", "O(n)")
def chromosome_to_cycle(chromosome):
    return [n for x in chromosome for n in ((2 * x - 1, 2 * x) if x > 0 else (-2 * x, -2 * x - 1))]


@problem("BA6G", read_chromosome, signed, lambda r, n: "(" + " ".join(map(str, chromosome_to_cycle(_perm(r, 4 * n)))) + ")", "The inverse of BA6F.", "Take the nodes two by two. The larger one gives the block, their order gives the sign.", "O(n)")
def cycle_to_chromosome(nodes):
    return [b // 2 if a < b else -(a // 2) for a, b in zip(nodes[::2], nodes[1::2])]


def _same_edges(a, b): return any_order([tuple(sorted(e)) for e in a], [tuple(sorted(e)) for e in b])


@problem("BA6H", lambda t: (read_genome(t),), edge_text, lambda r, n: genome_text(_genome(r, n)), "Return the coloured edges: for each block, the pair (its last node, first node of the next block). Chromosomes are circular.",
         "Apply BA6F, then pair node 2 with 3, 4 with 5, …, and the last with the first.", "O(n)", _same_edges)
def colored_edges(genome):
    out = []
    for c in genome: n = chromosome_to_cycle(c); n = n[1:] + n[:1]; out += list(zip(n[::2], n[1::2]))
    return out


@problem("BA6I", lambda t: (read_edges(t),), genome_text, lambda r, n: edge_text(colored_edges(_genome(r, n))), "Return the genome that has these coloured edges.",
         "Alternate between the two ends of a block (2x-1 and 2x) and a coloured edge until you are back.", "O(n)", lambda a, b: canonical(a) == canonical(b))
def graph_to_genome(edges):
    to, other = partners(edges), lambda x: x + 1 if x % 2 else x - 1
    left, genome = set(to), []
    while left:
        start = node = min(left); nodes = []
        while not nodes or node != start: nodes += [node, other(node)]; node = to[other(node)]
        left -= set(nodes); genome.append(cycle_to_chromosome(nodes))
    return genome


def _read_break(first):
    return lambda t: (lambda a, b: (first(a), *(int(x) for x in b.split(","))))(*lines_of(t))


def _break_line(r, g): (a, b), (c, d) = r.sample(colored_edges(g), 2); return f"{a}, {b}, {c}, {d}"


@problem("BA6J", _read_break(read_edges), edge_text, lambda r, n: (lambda g: edge_text(colored_edges(g)) + "\n" + _break_line(r, g))(_genome(r, n)), "Replace the coloured edges (i, i2) and (j, j2) with (i, j) and (i2, j2).",
         "An edge may be stored in either direction.", "O(n)", _same_edges)
def two_break_on_edges(edges, i, i2, j, j2):
    return [e for e in edges if set(e) not in ({i, i2}, {j, j2})] + [(i, j), (i2, j2)]


@problem("BA6K", _read_break(read_genome), genome_text, lambda r, n: (lambda g: genome_text(g) + "\n" + _break_line(r, g))(_genome(r, n)), "Apply the 2-break of BA6J to a genome.",
         "Genome to edges, 2-break, edges to genome.", "O(n)", lambda a, b: canonical(a) == canonical(b))
def two_break_on_genome(genome, i, i2, j, j2):
    return graph_to_genome(two_break_on_edges(colored_edges(genome), i, i2, j, j2))
