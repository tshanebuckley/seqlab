"""A03: assemble a piece of a real genome."""
import random
from collections import defaultdict

from .core import cases, project
from .a01 import genome

P = project("A03", "Assemble a genome from its words",
            "Build a de Bruijn graph from k-letter words, walk through every edge once, and report the contigs: the stretches an assembler can be sure of. "
            "The words come from a real bacterial genome.", "A03_genome_assembly")


def kmers_of(text, k): return sorted({text[i:i + k] for i in range(len(text) - k + 1)})


def _graph_cases():
    g = genome(); return [(["GAGG", "CAGG", "GGGG", "GGGA", "CAGG", "AGGG", "GGAG"],), (kmers_of(g[:2000], 8),), (kmers_of(g[5000:25_000], 21),)]


@P.task(3, "Return the de Bruijn graph of a list of k-letter words as a dictionary: for each word, an edge from its first k−1 letters to its last k−1 letters. "
           "Each key maps to the sorted list of the nodes it points to; a word listed twice gives two edges.",
        "One pass: graph[word[:-1]].append(word[1:]), then sort each list.", cases(lambda *a: de_bruijn(*a), _graph_cases, label=lambda a: f"{len(a[0]):,} words of length {len(a[0][0])}"))
def de_bruijn(kmers):
    graph = defaultdict(list)
    for w in kmers: graph[w[:-1]].append(w[1:])
    return {node: sorted(to) for node, to in graph.items()}


def _path_graph(n, extra, seed):
    r = random.Random(seed); nodes = [r.randrange(n) for _ in range(extra)]; g = defaultdict(list)
    for a, b in zip(nodes, nodes[1:]): g[a].append(b)
    return dict(g)


def _path_inputs():
    g = genome(); out = [({0: [2], 1: [3], 2: [1], 3: [0, 4], 6: [3, 7], 7: [8], 8: [9], 9: [6]},), (_path_graph(6, 40, 1),), (_path_graph(300, 5000, 2),)]
    text = g[40_000:70_000]; words = [text[i:i + 16] for i in range(len(text) - 15)]; out.append((de_bruijn(words),)); return out


def _path_ok(fn):
    for n, (graph,) in enumerate(_path_inputs(), 1):
        got = list(fn({k: list(v) for k, v in graph.items()})); edges = sorted((a, b) for a, to in graph.items() for b in to)
        if sorted(zip(got, got[1:])) != edges: return 0.0, f"Case {n} ({len(edges):,} edges): your walk of {len(got):,} nodes does not use every edge exactly once."
    return 1.0, "Every edge is used exactly once in all 4 graphs, the last built from 30,000 letters of the genome."


@P.task(5, "`graph` maps each node to the list of nodes it points to, and has a path that uses every edge exactly once. Return such a path as a list of nodes. "
           "The largest graph has 30,000 edges: recursion will hit Python's limit.",
        "Start at the node with one more outgoing than incoming edge (any node if there is none). Hierholzer with an explicit stack: walk until stuck, then pop nodes onto the path; reverse at the end.", _path_ok)
def eulerian_path(graph):
    out = {a: list(to) for a, to in graph.items()}; balance = defaultdict(int)
    for a, to in graph.items():
        balance[a] += len(to)
        for b in to: balance[b] -= 1
    start = next((n for n, v in balance.items() if v == 1), next(iter(graph))); stack, path = [start], []
    while stack:
        if out.get(stack[-1]): stack.append(out[stack[-1]].pop())
        else: path.append(stack.pop())
    return path[::-1]


def _contig_cases():
    g = genome(); return [(["ATG", "ATG", "TGT", "TGG", "CAT", "GGA", "GAT", "AGA"],), (kmers_of(g[:3000], 9),), (kmers_of(g[100_000:130_000], 15),), (kmers_of(g[100_000:130_000], 31),)]


@P.task(6, "Return the contigs of a list of k-letter words: the strings spelled by the maximal non-branching paths of their de Bruijn graph (paths whose inner nodes have exactly one edge in and one edge out). "
           "Any order. The last two cases are the same 30,000 letters of the genome with k = 15 and k = 31: compare how many contigs you get.",
        "Count edges in and out of every node. From every node that is not 1-in-1-out, follow each outgoing edge through 1-in-1-out nodes. Cycles made only of 1-in-1-out nodes are contigs too.",
        cases(lambda *a: contigs(*a), _contig_cases, same=lambda a, b: sorted(a) == sorted(b), label=lambda a: f"{len(a[0]):,} words of length {len(a[0][0])}"))
def contigs(kmers):
    out, n_in = defaultdict(list), defaultdict(int)
    for w in kmers: out[w[:-1]].append(w[1:]); n_in[w[1:]] += 1
    simple = lambda node: n_in[node] == 1 and len(out.get(node, ())) == 1
    found, used = [], set()
    for node in list(out):
        if simple(node): continue
        for nxt in out[node]:
            text = node + nxt[-1]
            while simple(nxt): used.add(nxt); nxt = out[nxt][0]; text += nxt[-1]
            found.append(text)
    for node in list(out):                                                    # cycles that touch no branching node
        if simple(node) and node not in used:
            used.add(node); text, nxt = node, out[node][0]
            while nxt != node: used.add(nxt); text += nxt[-1]; nxt = out[nxt][0]
            found.append(text + nxt[-1])
    return found
