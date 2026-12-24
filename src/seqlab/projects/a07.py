"""A07: evolutionary trees."""
import itertools

import numpy as np

from .core import cases, project

P = project("A07", "Build a tree from distances, and score one from sequences",
            "Compute the length of a leaf's branch from a distance matrix, rebuild a whole tree by neighbour joining, and count the fewest mutations a given tree needs to explain a set of sequences.", "A07_trees")


def random_tree(n, seed):
    """An unrooted binary tree with leaves 0..n−1 as a list of edges (u, v, length), and the matrix of distances between its leaves."""
    r = np.random.default_rng(seed); edges = [(0, n, int(r.integers(1, 20))), (1, n, int(r.integers(1, 20))), (2, n, int(r.integers(1, 20)))]; nxt = n + 1
    for leaf in range(3, n):
        u, v, w = edges.pop(int(r.integers(len(edges)))); cut = int(r.integers(1, int(w))) if w >= 2 else w / 2
        edges += [(u, nxt, cut), (nxt, v, w - cut), (leaf, nxt, int(r.integers(1, 20)))]; nxt += 1
    return edges, leaf_distances(edges, n)


def leaf_distances(edges, n):
    """Distances between the leaves 0..n−1 of a tree given as edges (u, v, length)."""
    near = {}
    for u, v, w in edges: near.setdefault(u, []).append((v, w)); near.setdefault(v, []).append((u, w))
    D = np.zeros((n, n))
    for start in range(n):
        dist, stack = {start: 0.0}, [start]
        while stack:
            x = stack.pop()
            for y, w in near[x]:
                if y not in dist: dist[y] = dist[x] + w; stack.append(y)
        D[start] = [dist[j] for j in range(n)]
    return D


def _limb_cases():
    out = [(np.array([[0, 13, 21, 22], [13, 0, 12, 13], [21, 12, 0, 13], [22, 13, 13, 0]]), 1)]
    for n, seed in ((5, 1), (12, 2), (40, 3)):
        D = random_tree(n, seed)[1]; out += [(D, 0), (D, n - 1)]
    return out


@P.task(3, "`D` is a matrix of distances between the leaves of a tree, and fits that tree exactly. Return the length of the branch that joins leaf j to the rest of the tree.",
        "The smallest value of (D[i][j] + D[j][k] − D[i][k]) / 2 over all pairs of other leaves i and k.", cases(lambda *a: limb_length(*a), _limb_cases, label=lambda a: f"{len(a[0])} leaves, leaf {a[1]}"))
def limb_length(D, j):
    D = np.asarray(D, float); others = [i for i in range(len(D)) if i != j]
    return float(min((D[i, j] + D[j, k] - D[i, k]) / 2 for i, k in itertools.combinations(others, 2)))


def _joining_ok(fn):
    for n, seed in ((4, 4), (9, 5), (30, 6), (80, 7)):
        D = random_tree(n, seed)[1]; edges = [tuple(e) for e in fn(D.copy())]
        if len(edges) != 2 * n - 3: return 0.0, f"For {n} leaves a binary tree without a root has {2 * n - 3} edges; you returned {len(edges)}."
        try: got = leaf_distances(edges, n)
        except KeyError: return 0.0, f"For {n} leaves: your edges do not connect all the leaves 0 to {n - 1}."
        if not np.allclose(got, D, atol=1e-6): return 0.0, f"For {n} leaves: the distances between leaves in your tree differ from the matrix by up to {np.abs(got - D).max():.3g}."
    return 1.0, "Your trees reproduce all four distance matrices, up to 80 leaves."


@P.task(7, "`D` is an n × n matrix of distances that fits some tree exactly. Rebuild the tree by neighbour joining and return its edges as a list of (node, node, length). Leaves are numbered 0 to n − 1; "
           "give each inner node any new number from n upwards. Graded by comparing the distances between leaves in your tree with the matrix.",
        "Repeat until two nodes remain: with r = row sums, join the pair that minimises (m − 2)·D[i][j] − r[i] − r[j]; the new node u has branches (D[i][j] + (r[i] − r[j])/(m − 2))/2 to i and the rest to j, "
        "and distance (D[i][k] + D[j][k] − D[i][j])/2 to every other k.", _joining_ok)
def neighbor_joining(D):
    D = np.asarray(D, float).copy(); names = list(range(len(D))); nxt = len(D); edges = []
    while len(names) > 2:
        m = len(names); r = D.sum(1); Q = (m - 2) * D - r[:, None] - r[None, :]; np.fill_diagonal(Q, np.inf)
        i, j = sorted(np.unravel_index(Q.argmin(), Q.shape)); to_i = (D[i, j] + (r[i] - r[j]) / (m - 2)) / 2
        edges += [(names[i], nxt, float(to_i)), (names[j], nxt, float(D[i, j] - to_i))]
        new = (D[i] + D[j] - D[i, j]) / 2; keep = [k for k in range(m) if k not in (i, j)]
        D = np.vstack([np.c_[D[np.ix_(keep, keep)], new[keep]], np.r_[new[keep], 0]]); names = [names[k] for k in keep] + [nxt]; nxt += 1
    edges.append((names[0], names[1], float(D[0, 1]))); return edges


def _evolve(n, length, seed, rate=0.08):
    """A random rooted binary tree as nested pairs of leaf names, with sequences that mutated along it."""
    r = np.random.default_rng(seed); nodes = [(f"s{i}", None) for i in range(n)]
    while len(nodes) > 1:
        i, j = sorted(r.choice(len(nodes), 2, replace=False)); b = nodes.pop(j); a = nodes.pop(i); nodes.append(((a[0], b[0]), None))
    tree = nodes[0][0]; seqs = {}

    def down(node, s):
        s = s.copy(); hit = r.random(length) < rate; s[hit] = r.choice(list("ACGT"), hit.sum())
        if isinstance(node, str): seqs[node] = "".join(s)
        else: down(node[0], s); down(node[1], s)
    down(tree, r.choice(list("ACGT"), length)); return tree, seqs


def _parsimony_cases():
    return [((("a", "b"), ("c", "d")), dict(a="A", b="A", c="C", d="C")), ((("a", "c"), ("b", "d")), dict(a="A", b="A", c="C", d="C")), (("a", "b"), dict(a="ACGT", b="ACGA")),
            ((("a", ("b", "c")), ("d", ("e", "f"))), dict(a="CAAATCCC", b="ATTGCGAC", c="CTGCGCTG", d="ATGGACGA", e="AGTGCCGA", f="TTAGACGC")), _evolve(12, 60, 1), _evolve(60, 300, 2)]


@P.task(5, "`tree` is a rooted binary tree written as nested pairs of leaf names, for example (('a', 'b'), ('c', 'd')). `sequences` maps each leaf name to a sequence; all have the same length. "
           "Return the smallest total number of letter changes along the branches, over all ways of labelling the inner nodes.",
        "Fitch's rule, one position at a time, from the leaves up: a node's set is the intersection of its children's sets if that is not empty, otherwise their union at the cost of one change.",
        cases(lambda *a: parsimony_score(*a), _parsimony_cases, same=lambda a, b: a == b, label=lambda a: f"{len(a[1])} leaves, {len(next(iter(a[1].values())))} positions"))
def parsimony_score(tree, sequences):
    changes = 0

    def sets(node):
        nonlocal changes
        if isinstance(node, str): return [{c} for c in sequences[node]]
        left, right = sets(node[0]), sets(node[1]); out = []
        for a, b in zip(left, right):
            if a & b: out.append(a & b)
            else: out.append(a | b); changes += 1
        return out
    sets(tree); return changes
