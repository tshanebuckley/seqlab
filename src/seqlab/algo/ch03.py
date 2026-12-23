"""Chapter 3: how do we assemble genomes? Graphs."""
import random
from collections import Counter, defaultdict

from .core import adjacency, any_order, dna, lines_of, path, problem, rows, words


def read_graph(text):
    """Lines such as `0 -> 1,2` become {0: [1, 2]}. Integer nodes become integers."""
    g = {}
    for l in lines_of(text):
        u, vs = l.split("->"); node = lambda s: int(s) if s.strip().lstrip("-").isdigit() else s.strip()
        g.setdefault(node(u), []).extend(node(v) for v in vs.split(","))
    return (g,)


def _shuffled(r, xs): xs = list(xs); r.shuffle(xs); return "\n".join(xs)


@problem("BA3A", "i s", rows, lambda r, n: f"{r.randint(2, 5)}\n{dna(r, 15 * n)}", "Return all words of length `k` in `text`, with repeats, in any order.",
         "There are len(text) - k + 1 of them.", "O(n k)", any_order)
def composition(k, text):
    return sorted(text[i:i + k] for i in range(len(text) - k + 1))


@problem("BA3B", "*s", str, lambda r, n: (lambda s: "\n".join(s[i:i + 5] for i in range(len(s) - 4)))(dna(r, 12 * n)),
         "Each word overlaps the next by all but one letter. Return the string that they spell.", "The first word, then the last letter of each further one.", "O(n)")
def spell_path(words):
    return words[0] + "".join(w[-1] for w in words[1:])


@problem("BA3C", "*s", adjacency, lambda r, n: _shuffled(r, set(composition(3, dna(r, 12 * n)))),
         "Return the overlap graph as a dictionary: word -> list of words whose first k - 1 letters equal its last k - 1.",
         "Group the words by prefix first. Then each lookup is one step instead of a scan.", "O(n k + edges)", any_order)
def overlap_graph(patterns):
    by_prefix = defaultdict(list)
    for p in patterns: by_prefix[p[:-1]].append(p)
    return {p: by_prefix[p[1:]] for p in patterns if by_prefix.get(p[1:])}


@problem("BA3D", "i s", adjacency, lambda r, n: f"{r.randint(3, 4)}\n{dna(r, 15 * n)}",
         "Return the de Bruijn graph of `text`: each k-long word is an edge from its prefix to its suffix. Keep repeated edges.",
         "Nodes are words of length k - 1. Equal words share one node without any extra work.", "O(n k)", any_order)
def de_bruijn_from_text(k, text):
    return de_bruijn(composition(k, text))


@problem("BA3E", "*s", adjacency, lambda r, n: _shuffled(r, composition(4, dna(r, 15 * n))),
         "Return the de Bruijn graph of a collection of words. Keep repeated edges.", "The same graph as BA3D: the text itself is never needed.", "O(n k)", any_order)
def de_bruijn(patterns):
    graph = defaultdict(list)
    for p in patterns: graph[p[:-1]].append(p[1:])
    return dict(graph)


def _walk_graph(r, n, closed):
    m = 4 + 2 * n; walk = [0] + [r.randrange(m) for _ in range(5 * n + 4)]
    if closed: walk.append(0)
    else: walk.append(m)                                                            # a node that is only ever entered
    g = defaultdict(list)
    for a, b in zip(walk, walk[1:]): g[a].append(b)
    return "\n".join(f"{u} -> {','.join(map(str, vs))}" for u, vs in g.items())


def uses_each_edge_once(graph, walk):
    return Counter(zip(walk, walk[1:])) == Counter((u, v) for u in graph for v in graph[u])


@problem("BA3F", read_graph, path, lambda r, n: _walk_graph(r, n, True), "Return a cycle, as a list of nodes, that uses every edge exactly once. It exists.",
         "Walk until you are stuck, which can only happen at the start. Then insert detours from nodes that still have unused edges. A stack does both at once.", "O(edges)",
         valid=lambda a, x, ref: x[0] == x[-1] and uses_each_edge_once(a[0], x))
def eulerian_cycle(graph):
    return _euler(graph, next(iter(graph)))


def _euler(graph, start):
    left = {u: list(vs) for u, vs in graph.items()}; stack, done = [start], []
    while stack:
        if left.get(stack[-1]): stack.append(left[stack[-1]].pop())                 # follow any unused edge
        else: done.append(stack.pop())                                            # stuck: this node is finished
    return done[::-1]


@problem("BA3G", read_graph, path, lambda r, n: _walk_graph(r, n, False), "Return a path that uses every edge exactly once. It exists.",
         "Start at the node with one more outgoing than incoming edge.", "O(edges)", valid=lambda a, x, ref: uses_each_edge_once(a[0], x))
def eulerian_path(graph):
    balance = Counter({u: len(vs) for u, vs in graph.items()}); balance.subtract(v for vs in graph.values() for v in vs)
    start = next((u for u, b in balance.items() if b == 1), next(iter(graph)))
    return _euler(graph, start)


@problem("BA3H", "i *s", str, lambda r, n: "5\n" + _shuffled(r, composition(5, dna(r, 25 * n))), "Return a string whose words of length `k` are exactly `patterns`.",
         "Chain what you have: de Bruijn graph, Eulerian path, spell.", "O(n k)", valid=lambda a, x, ref: composition(a[0], x) == sorted(a[1]))
def reconstruct(k, patterns):
    return spell_path(eulerian_path(de_bruijn(patterns)))


@problem("BA3I", "i", str, lambda r, n: str(min(2 + n, 9)), "Return a circular 0/1 string that contains every binary word of length `k` exactly once.",
         "All 2^k words form a de Bruijn graph in which each node has two edges in and two out.", "O(2^k)",
         valid=lambda a, x, ref: len(x) == 2**a[0] and len({(x + x)[i:i + a[0]] for i in range(len(x))}) == 2**a[0] and set(x) <= set("01"))
def universal_circular_string(k):
    walk = eulerian_cycle(de_bruijn([format(i, f"0{k}b") for i in range(2**k)]))
    return "".join(node[-1] for node in walk[1:])


def _pairs(text, k, d): return [f"{text[i:i + k]}|{text[i + k + d:i + 2 * k + d]}" for i in range(len(text) - 2 * k - d + 1)]
def read_pairs(text):
    first, *rest = lines_of(text); k, d = map(int, first.split()); return k, d, [tuple(l.strip("()").split("|")) for l in rest]


@problem("BA3J", read_pairs, str, lambda r, n: "4 2\n" + _shuffled(r, _pairs(dna(r, 25 * n), 4, 2)),
         "`pairs` holds (first word, second word) with a gap of `d` between them. Return the string they came from.",
         "Nodes are pairs of prefixes, edges are pairs of words. Some Eulerian paths spell nonsense: check that both halves agree and try another if not.",
         "O(n k) per path", valid=lambda a, x, ref: sorted(_pairs(x, a[0], a[1])) == sorted("|".join(p) for p in a[2]))
def reconstruct_from_pairs(k, d, pairs):
    graph = defaultdict(list)
    for a, b in pairs: graph[(a[:-1], b[:-1])].append((a[1:], b[1:]))
    rng = random.Random(0)
    for _ in range(100_000):
        for vs in graph.values(): rng.shuffle(vs)
        walk = eulerian_path(graph); text = spell_gapped(k, d, walk)
        if text: return text


@problem("BA3K", "*s", words, lambda r, n: _shuffled(r, composition(3, dna(r, 15 * n))), "Return all contigs: the strings spelled by the longest unbranched paths of the de Bruijn graph.",
         "BA3M does the graph work. Then spell each path.", "O(n k)", any_order)
def contigs(patterns):
    return sorted(spell_path(p) for p in unbranched_paths(de_bruijn(patterns)))


@problem("BA3L", read_pairs, str, lambda r, n: "4 2\n" + "\n".join(_pairs(dna(r, 25 * n), 4, 2)), "The pairs are already in the right order. Return the string that they spell.",
         "Spell the first words and the second words separately. The second string is the first one shifted by k + d.", "O(n)")
def spell_gapped(k, d, pairs):
    a, b = spell_path([p[0] for p in pairs]), spell_path([p[1] for p in pairs])
    shift = k + d                                                                   # where the second words start
    return a + b[len(b) - shift:] if a[shift:] == b[:len(b) - shift] else None


def _branching(r, n):
    m = 6 * n; g = {i: [] for i in range(m)}
    for i in range(m - 1): g[i].append(i + 1)
    for _ in range(n + 1): g[r.randrange(m - 1)].append(r.randrange(m))
    c = m + 1; g[c], g[c + 1], g[c + 2] = [c + 1], [c + 2], [c]                       # one isolated cycle
    return "\n".join(f"{u} -> {','.join(map(str, vs))}" for u, vs in g.items() if vs)


def _rotate(p):
    if p[0] != p[-1] or len(p) < 2: return tuple(p)
    i = p.index(min(p)); q = p[:-1]; return tuple(q[i:] + q[:i] + [q[i]])


@problem("BA3M", read_graph, lambda ps: "\n".join(map(path, ps)), _branching, "Return all longest paths whose inner nodes have exactly one edge in and one edge out. Include isolated cycles.",
         "Start a path at every edge that leaves a node which is not 1-in-1-out. What remains untouched afterwards are isolated cycles.", "O(edges)",
         lambda a, b: any_order([_rotate(list(p)) for p in a], [_rotate(list(p)) for p in b]))
def unbranched_paths(graph):
    into = Counter(v for vs in graph.values() for v in vs)
    simple = lambda v: into[v] == 1 and len(graph.get(v, [])) == 1
    paths, used = [], set()
    for u in graph:
        if not simple(u):
            for v in graph[u]:
                p = [u, v]
                while simple(p[-1]): used.add(p[-1]); p.append(graph[p[-1]][0])
                paths.append(p)
    for u in graph:
        if simple(u) and u not in used:
            p = [u]
            while len(p) == 1 or p[-1] != u: used.add(p[-1]); p.append(graph[p[-1]][0])
            paths.append(p)
    return paths
