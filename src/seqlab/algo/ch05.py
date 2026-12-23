"""Chapter 5: how do we compare DNA sequences? Dynamic programming."""
from collections import Counter
from itertools import product

import numpy as np

from .ch03 import read_graph
from .core import AMINO, dna, lines_of, mutate, num, path, problem, protein, words

LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def _matrix(text):
    """Lower triangle of a symmetric table, letters in alphabetical order."""
    m = {}
    for i, line in enumerate(text.split("\n")[1:-1]):
        for j, v in enumerate(line.split()): m[LETTERS[i], LETTERS[j]] = m[LETTERS[j], LETTERS[i]] = int(v)
    return m


BLOSUM62 = _matrix("""
4
0 9
-2 -3 6
-1 -4 2 5
-2 -2 -3 -3 6
0 -3 -1 -2 -3 6
-2 -3 -1 0 -1 -2 8
-1 -1 -3 -3 0 -4 -3 4
-1 -3 -1 1 -3 -2 -1 -3 5
-1 -1 -4 -3 0 -4 -3 2 -2 4
-1 -1 -3 -2 0 -3 -2 1 -1 2 5
-2 -3 1 0 -3 0 1 -3 0 -3 -2 6
-1 -3 -1 -1 -4 -2 -2 -3 -1 -3 -2 -2 7
-1 -3 0 2 -3 -2 0 -3 1 -2 0 0 -1 5
-1 -3 -2 0 -3 -2 0 -3 2 -2 -1 0 -2 1 5
1 -1 0 0 -2 0 -1 -2 0 -2 -1 1 -1 0 -1 4
0 -1 -1 -1 -2 -2 -2 -1 -1 -1 -1 0 -1 -1 -1 1 5
0 -1 -3 -2 -1 -3 -3 3 -2 1 1 -3 -2 -2 -3 -2 0 4
-3 -2 -4 -3 1 -2 -2 -3 -3 -2 -1 -4 -4 -2 -3 -3 -2 -3 11
-2 -2 -3 -2 3 -3 2 -1 -2 -1 -1 -2 -3 -1 -2 -2 -2 -1 2 7
""")
PAM250 = _matrix("""
2
-2 12
0 -5 4
0 -5 3 4
-3 -4 -6 -5 9
1 -3 1 0 -5 5
-1 -3 1 1 -2 -2 6
-1 -2 -2 -2 1 -3 -2 5
-1 -5 0 0 -5 -2 0 -2 5
-2 -6 -4 -3 2 -4 -2 2 -3 6
-1 -5 -3 -2 0 -3 -2 2 0 4 6
0 -4 2 1 -3 0 2 -2 1 -3 -2 2
1 -3 -1 -1 -5 0 0 -2 -1 -3 -2 0 6
0 -5 2 2 -5 -1 3 -2 1 -2 -1 1 0 4
-2 -4 -1 -1 -4 -3 2 -2 3 -3 0 0 0 1 6
1 0 0 0 -3 1 -1 -1 0 -3 -2 1 1 -1 0 2
1 -2 0 0 -3 0 -1 0 0 -2 -1 0 0 -1 -1 1 3
0 -2 -2 -2 -1 -1 -2 4 -2 2 2 -2 -1 -2 -2 -1 0 4
-6 -8 -7 -7 0 -7 -3 -5 -3 -2 -4 -4 -6 -5 2 -2 -5 -6 17
-3 0 -4 -4 7 -5 0 -1 -4 -1 -2 -2 -5 -4 -4 -3 -3 -2 0 10
""")


@problem("BA5A", "i I", num, lambda r, n: f"{r.randint(20, 100 * n)}\n1," + ",".join(map(str, sorted(r.sample(range(2, 30), 3)))),
         "Return the smallest number of coins that adds up to `money`.", "The last coin is one of the given ones. Everything before it is a smaller version of the same problem.", "O(money · coins)")
def min_coins(money, coins):
    best = [0] + [money + 1] * money
    for m in range(1, money + 1): best[m] = min((best[m - c] + 1 for c in coins if c <= m), default=money + 1)
    return best[money]


def _grid(r, n):
    a, b = 2 + n, 3 + n; g = lambda x, y: "\n".join(words([r.randint(0, 9) for _ in range(y)]) for _ in range(x))
    return f"{a} {b}\n{g(a, b + 1)}\n-\n{g(a + 1, b)}"


def _read_grid(text):
    first, *rest = lines_of(text); n, m = map(int, first.split()); nums = [[int(x) for x in l.split()] for l in rest if l.strip("-")]
    return n, m, nums[:n], nums[n:]


@problem("BA5B", _read_grid, num, _grid, "Return the length of the longest path from the top left to the bottom right corner. `down[i][j]` leaves crossing (i, j) downwards, `right[i][j]` to the right.",
         "Fill the first column, then the first row, then every cell from the cells above and to the left.", "O(n m)")
def manhattan(n, m, down, right):
    s = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i or j: s[i][j] = max(([s[i - 1][j] + down[i - 1][j]] if i else []) + ([s[i][j - 1] + right[i][j - 1]] if j else []))
    return s[n][m]


def is_subsequence(x, s): it = iter(s); return all(c in it for c in x)


@problem("BA5C", "s s", str, lambda r, n: (lambda s: s + "\n" + mutate(r, s, 0.3))(dna(r, 12 * n)), "Return a longest common subsequence of `v` and `w`. Letters keep their order but need not be adjacent.",
         "A global alignment with 1 for a match, 0 for a gap, and no mismatches. Walk back through the table to read the answer.", "O(n m)",
         valid=lambda a, x, ref: len(x) == len(ref) and is_subsequence(x, a[0]) and is_subsequence(x, a[1]))
def lcs(v, w):
    s = [[0] * (len(w) + 1) for _ in range(len(v) + 1)]
    for i, a in enumerate(v, 1):
        for j, b in enumerate(w, 1): s[i][j] = s[i - 1][j - 1] + 1 if a == b else max(s[i - 1][j], s[i][j - 1])
    i, j, out = len(v), len(w), ""
    while i and j:
        if v[i - 1] == w[j - 1]: out = v[i - 1] + out; i -= 1; j -= 1
        elif s[i - 1][j] >= s[i][j - 1]: i -= 1
        else: j -= 1
    return out


def _read_dag(text):
    a, b, *rest = lines_of(text); g = {}
    for l in rest: u, t = l.split("->"); v, w = t.split(":"); g.setdefault(int(u), []).append((int(v), int(w)))
    return int(a), int(b), g


def _dag(r, n):
    m = 5 + 3 * n; e = {(i, i + 1) for i in range(m)} | {tuple(sorted(r.sample(range(m + 1), 2))) for _ in range(4 * n)}
    return f"1\n{m}\n" + "\n".join(f"{u}->{v}:{r.randint(1, 30)}" for u, v in sorted(e))


def _dag_ok(a, x, ref):
    (length, p), g = x, a[2]; return length == ref[0] and p[0] == a[0] and p[-1] == a[1] and sum(max(w for v2, w in g[u] if v2 == v) for u, v in zip(p, p[1:])) == length


@problem("BA5D", _read_dag, lambda x: f"{x[0]}\n{path(x[1])}", _dag, "`graph` maps a node to (next node, weight) pairs and has no cycles. Return the length of a longest path from `source` to `sink`, and the path.",
         "Visit nodes in topological order (BA5N). Nodes that the source cannot reach must not count as length 0.", "O(nodes + edges)", valid=_dag_ok)
def longest_path(source, sink, graph):
    best, back = {source: 0}, {}
    for u in topological_order({u: [v for v, _ in vs] for u, vs in graph.items()}):
        if u in best:
            for v, w in graph.get(u, []):
                if best[u] + w > best.get(v, -1): best[v], back[v] = best[u] + w, u
    p = [sink]
    while p[-1] != source: p.append(back[p[-1]])
    return best[sink], p[::-1]


# ---------------------------------------------------------------- one table, four kinds of alignment
def align(v, w, score, gap, mode="global"):
    """Fill the table, then walk back. Modes differ only in where a path may start and end for free.
    global: corner to corner. local: anywhere. fitting: all of w, part of v. overlap: a suffix of v and a prefix of w."""
    n, m = len(v), len(w); s = [[0] * (m + 1) for _ in range(n + 1)]; back = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            options = []
            if i and j: options.append((s[i - 1][j - 1] + score(v[i - 1], w[j - 1]), "diag"))
            if i: options.append((s[i - 1][j] - gap, "up"))
            if j: options.append((s[i][j - 1] - gap, "left"))
            if (i, j) == (0, 0) or mode == "local" or (mode in ("fitting", "overlap") and j == 0): options.append((0, ""))
            s[i][j], back[i][j] = max(options)
    ends = {"global": [(n, m)], "local": product(range(n + 1), range(m + 1)), "fitting": [(i, m) for i in range(n + 1)], "overlap": [(n, j) for j in range(m + 1)]}[mode]
    i, j = max(ends, key=lambda e: s[e[0]][e[1]]); total = s[i][j]; a, b = [], []
    while back[i][j]:
        d = back[i][j]
        if d != "left": i -= 1
        if d != "up": j -= 1
        a.append("-" if d == "left" else v[i]); b.append("-" if d == "up" else w[j])
    return total, "".join(a[::-1]), "".join(b[::-1])


def simple(match, mismatch): return lambda a, b: match if a == b else -mismatch
def three(x): return "\n".join(map(str, x))


def _alignment_ok(score, gap, mode, extend=None):
    def ok(args, x, ref):
        (total, a, b), (v, w) = x, args; pa, pb = a.replace("-", ""), b.replace("-", ""); s, state = 0, None
        for p, q in zip(a, b, strict=True):
            now = "a" if p == "-" else "b" if q == "-" else None
            s += score(p, q) if now is None else -(extend if extend is not None and now == state else gap); state = now
        place = {"global": pa == v and pb == w, "local": pa in v and pb in w, "fitting": pa in v and pb == w, "overlap": v.endswith(pa) and w.startswith(pb)}[mode]
        return place and s == total == ref[0]
    return ok


def _prot(r, n): s = protein(r, 10 * n); return s + "\n" + mutate(r, s, 0.4, AMINO)
def _blosum(a, b): return BLOSUM62[a, b]
def _pam(a, b): return PAM250[a, b]


@problem("BA5E", "s s", three, _prot, "Global alignment of two proteins with BLOSUM62 and a gap penalty of 5. Return (score, first row, second row), with - for gaps.",
         "Three choices per cell: diagonal, from above, from the left. Store which one won.", "O(n m)", valid=_alignment_ok(_blosum, 5, "global"))
def global_alignment(v, w):
    return align(v, w, _blosum, 5, "global")


@problem("BA5F", "s s", three, lambda r, n: (lambda core: protein(r, 5 * n) + core + protein(r, 4 * n) + "\n" + protein(r, 3 * n) + mutate(r, core, 0.3, AMINO) + protein(r, 6 * n))(protein(r, 10 * n)),
         "Local alignment with PAM250 and a gap penalty of 5: the best alignment of any piece of `v` with any piece of `w`.",
         "A fourth choice in every cell: 0, start afresh. End at the largest value in the whole table.", "O(n m)", valid=_alignment_ok(_pam, 5, "local"))
def local_alignment(v, w):
    return align(v, w, _pam, 5, "local")


@problem("BA5G", "s s", num, _prot, "Return the edit distance: the fewest substitutions, insertions and deletions that turn `v` into `w`.",
         "Minimise instead of maximise. Only the previous row is needed.", "O(n m)")
def edit_distance(v, w):
    row = list(range(len(w) + 1))
    for i, a in enumerate(v, 1):
        new = [i]
        for j, b in enumerate(w, 1): new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


@problem("BA5H", "s s", three, lambda r, n: (lambda s: dna(r, 10 * n) + mutate(r, s, 0.3) + dna(r, 10 * n) + "\n" + s)(dna(r, 8 * n)),
         "Fitting alignment: all of `w` against the best piece of `v`. Match 1, mismatch and gap -1.",
         "Skipping the start of v is free (zeros in the first column), and so is skipping its end (best value of the last column).", "O(n m)", valid=_alignment_ok(simple(1, 1), 1, "fitting"))
def fitting_alignment(v, w):
    return align(v, w, simple(1, 1), 1, "fitting")


@problem("BA5I", "s s", three, lambda r, n: (lambda s: dna(r, 10 * n) + s + "\n" + mutate(r, s, 0.2) + dna(r, 10 * n))(dna(r, 10 * n)),
         "Overlap alignment: a suffix of `v` with a prefix of `w`. Match 1, mismatch and gap -2.", "As BA5H, but the free end is now in w: take the best value of the last row.", "O(n m)", valid=_alignment_ok(simple(1, 2), 2, "overlap"))
def overlap_alignment(v, w):
    return align(v, w, simple(1, 2), 2, "overlap")


@problem("BA5J", "s s", three, _prot, "Global alignment with BLOSUM62 where the first position of a gap costs 11 and each further one costs 1.",
         "Three tables: ending in a match, in a gap in w, in a gap in v. Opening moves between tables, extending stays inside one.", "O(n m)", valid=_alignment_ok(_blosum, 11, "global", 1))
def affine_alignment(v, w, opening=11, extend=1):
    n, m, low = len(v), len(w), float("-inf"); T = {k: [[low] * (m + 1) for _ in range(n + 1)] for k in "MXY"}; back = {}
    T["M"][0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j: s, k = max((T[k][i - 1][j - 1], k) for k in "MXY"); T["M"][i][j], back["M", i, j] = s + _blosum(v[i - 1], w[j - 1]), k
            if i: T["X"][i][j], back["X", i, j] = max((T[k][i - 1][j] - (extend if k == "X" else opening), k) for k in "MXY")       # gap in w
            if j: T["Y"][i][j], back["Y", i, j] = max((T[k][i][j - 1] - (extend if k == "Y" else opening), k) for k in "MXY")       # gap in v
    total, k = max((T[k][n][m], k) for k in "MXY"); i, j, a, b = n, m, [], []
    while i or j:
        k_next = back[k, i, j]
        if k != "Y": i -= 1
        if k != "X": j -= 1
        a.append("-" if k == "Y" else v[i]); b.append("-" if k == "X" else w[j]); k = k_next
    return total, "".join(a[::-1]), "".join(b[::-1])


_B = np.array([[BLOSUM62[a, b] for b in LETTERS] for a in LETTERS])


def last_column(v, w, gap=5):
    """Scores of v[:i] against all of w, for every i, keeping one column at a time (numpy version of the usual loop)."""
    vi = np.array([LETTERS.index(c) for c in v], int); step = gap * np.arange(len(v) + 1); col = -step
    for c in w:
        new = col - gap; new[1:] = np.maximum(new[1:], col[:-1] + _B[vi, LETTERS.index(c)])
        col = np.maximum.accumulate(new + step) - step                              # vertical gaps, all at once
    return col


@problem("BA5K", "s s", lambda e: " ".join(f"({i}, {j})" for i, j in e), lambda r, n: (lambda s: s + "\n" + mutate(r, s, 0.4, AMINO) + "K")(protein(r, 10 * n)),
         "Return ((i, j), (k, l)): an edge of an optimal BLOSUM62, gap 5 alignment path that leaves the middle column j = len(w) // 2 for the next column or stays in it. Rows follow `v`.",
         "Best path through (i, middle) = score from the start + score to the end. The second half is the same calculation on reversed strings.", "O(n m) time, O(n) memory",
         valid=lambda a, x, ref: _middle_ok(a, x))
def middle_edge(v, w):
    mid = len(w) // 2; head, tail = last_column(v, w[:mid]), last_column(v[::-1], w[mid:][::-1])[::-1]
    i = int((head + tail).argmax()); after = last_column(v[::-1], w[mid + 1:][::-1])[::-1]
    options = [(after[i] - 5, (i, mid + 1))]
    if i < len(v): options += [(after[i + 1] + _blosum(v[i], w[mid]), (i + 1, mid + 1)), (tail[i + 1] - 5, (i + 1, mid))]
    return (i, mid), max(options)[1]


def _middle_ok(args, x):
    v, w = args; (i, j), (k, l) = x; f = lambda a, b: int(last_column(a, b)[-1])
    step = _blosum(v[i], w[j]) if (k, l) == (i + 1, j + 1) else -5 if (k, l) in ((i + 1, j), (i, j + 1)) else None
    return j == len(w) // 2 and f(v[:i], w[:j]) + step + f(v[k:], w[l:]) == f(v, w)


@problem("BA5L", "s s", three, _prot, "As BA5E, for strings of about 10,000 letters: the table no longer fits in memory.",
         "Find the middle edge (BA5K), then solve the two smaller rectangles in the same way. The total work only doubles.", "O(n m) time, O(n + m) memory", valid=_alignment_ok(_blosum, 5, "global"))
def linear_space_alignment(v, w):
    def solve(v, w):
        if not w: return v, "-" * len(v)
        if not v: return "-" * len(w), w
        if len(w) == 1: return align(v, w, _blosum, 5)[1:]
        (i, j), (k, l) = middle_edge(v, w); a, b = solve(v[:i], w[:j]); c, d = solve(v[k:], w[l:])
        return a + (v[i] if k > i else "-") + c, b + (w[j] if l > j else "-") + d
    a, b = solve(v, w)
    return sum(-5 if "-" in p else _blosum(*p) for p in zip(a, b)), a, b


@problem("BA5M", "s s s", three, lambda r, n: "\n".join(dna(r, 4 + 2 * min(n, 4)) for _ in range(3)), "Align three strings. A column scores 1 if all three letters agree and 0 otherwise. Return (score, row, row, row).",
         "A cube instead of a square: seven neighbours per cell, one for each way to put gaps.", "O(n³)",
         valid=lambda a, x, ref: tuple(s.replace("-", "") for s in x[1:]) == a and x[0] == ref[0] == sum(p == q == t for p, q, t in zip(*x[1:], strict=True)))
def three_way_alignment(u, v, w):
    steps = [d for d in product((0, 1), repeat=3) if any(d)]; s, back = {(0, 0, 0): 0}, {}
    for c in product(range(len(u) + 1), range(len(v) + 1), range(len(w) + 1)):
        if any(c):
            s[c], back[c] = max((s[p] + (d == (1, 1, 1) and u[p[0]] == v[p[1]] == w[p[2]]), d) for d in steps if min(p := tuple(x - y for x, y in zip(c, d))) >= 0)
    c = (len(u), len(v), len(w)); total, out = s[c], ["", "", ""]
    while any(c):
        d = back[c]; c = tuple(x - y for x, y in zip(c, d)); out = [(t[c[k]] if d[k] else "-") + out[k] for k, t in enumerate((u, v, w))]
    return int(total), *out


def _topological(a, x, ref):
    at = {u: i for i, u in enumerate(x)}; nodes = set(a[0]) | {v for vs in a[0].values() for v in vs}
    return len(x) == len(at) and set(at) == nodes and all(at[u] < at[v] for u, vs in a[0].items() for v in vs)


@problem("BA5N", read_graph, lambda xs: ", ".join(map(str, xs)), lambda r, n: (lambda t: "\n".join(f"{u} -> {','.join(map(str, vs))}" for u, vs in t.items()))((lambda o: {o[i]: sorted({o[j] for j in r.sample(range(i + 1, len(o)), min(2, len(o) - i - 1))}) for i in range(len(o) - 1)})(r.sample(range(20 * n), 6 + 3 * n))),
         "Return the nodes of a graph without cycles so that every edge points forward.", "Repeatedly take a node with no incoming edges left.", "O(nodes + edges)", valid=_topological)
def topological_order(graph):
    into = Counter(v for vs in graph.values() for v in vs); ready = [u for u in graph if not into[u]]; order = []
    while ready:
        u = ready.pop(); order.append(u)
        for v in graph.get(u, []):
            into[v] -= 1
            if not into[v]: ready.append(v)
    return order
