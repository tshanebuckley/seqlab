"""Chapter 7: which animal gave us SARS? Evolutionary trees.

A weighted tree is a dictionary {node: {neighbour: length}} that holds each edge in both directions. Leaves are 0 … n-1."""
from collections import defaultdict

from .core import dna, lines_of, matrix, num, problem


def tree_text(t): return "\n".join(f"{u}->{v}:{num(round(float(w), 3))}" for u in sorted(t) for v, w in sorted(t[u].items()))


def _read_tree(text):
    n, *rest = lines_of(text); t = defaultdict(dict)
    for l in rest: u, x = l.split("->"); v, w = x.split(":"); t[int(u)][int(v)] = int(w)
    return int(n), dict(t)


def _random_tree(r, n):
    """Grow an unrooted binary tree with n leaves by splitting a random edge for each new leaf."""
    t = {0: {n: 0}, 1: {n: 0}, 2: {n: 0}, n: {}}; w = lambda: r.randint(1, 15)
    for i in range(3): t[i][n] = t[n][i] = w()
    for leaf in range(3, n):
        u = r.choice(list(t)); v = r.choice(list(t[u])); x = n + leaf - 2
        del t[u][v], t[v][u]; t[x], t[leaf] = {}, {}
        for y in (u, v, leaf): t[x][y] = t[y][x] = w()
    return t


def _tree(r, n): t = _random_tree(r, 3 + 2 * n); return f"{3 + 2 * n}\n" + tree_text(t)
def _dist(r, n): return leaf_distances(3 + 2 * n, _random_tree(r, 3 + 2 * n))
def _additive(r, n): D = _dist(r, n); return f"{len(D)}\n{matrix(D)}"


def _noisy(r, n):
    D = _dist(r, n)
    for i in range(len(D)):
        for j in range(i): D[i][j] = D[j][i] = D[i][j] + r.randint(0, 3)
    return f"{len(D)}\n{matrix(D)}"


def _read_matrix(text): n, *rest = lines_of(text); return int(n), [[int(float(x)) for x in l.split()] for l in rest]


@problem("BA7A", _read_tree, matrix, _tree, "Return the matrix of path lengths between all pairs of leaves.", "Walk the tree from each leaf and add up lengths.", "O(n²)")
def leaf_distances(n, tree):
    out = []
    for leaf in range(n):
        d, stack = {leaf: 0}, [leaf]
        while stack:
            u = stack.pop()
            for v, w in tree[u].items():
                if v not in d: d[v] = d[u] + w; stack.append(v)
        out.append([d[j] for j in range(n)])
    return out


@problem("BA7B", lambda t: (lambda n, j, *m: (int(n), int(j), [[int(x) for x in l.split()] for l in m]))(*lines_of(t)), num, lambda r, n: (lambda D: f"{len(D)}\n{r.randrange(len(D))}\n{matrix(D)}")(_dist(r, n)),
         "Return the length of the branch that ends in leaf `j`, from the distances alone.", "For any two other leaves i and k, (D[i][j] + D[j][k] - D[i][k]) / 2 is at least the limb length. The smallest value is exact.", "O(n) if i is fixed, O(n²) otherwise")
def limb_length(n, j, D):
    i = (j + 1) % n
    return min(D[i][j] + D[j][k] - D[i][k] for k in range(n) if k not in (i, j)) // 2


def _fits(tolerance):
    def ok(args, x, ref):
        n = args[0]; a, b = leaf_distances(n, x), leaf_distances(n, ref)
        return all(len(x[u]) == 1 for u in range(n)) and len(x) == len(ref) and all(abs(p - q) <= tolerance for r1, r2 in zip(a, b) for p, q in zip(r1, r2))
    return ok


def _join(t, u, v, w): t.setdefault(u, {})[v] = w; t.setdefault(v, {})[u] = w


@problem("BA7C", _read_matrix, tree_text, _additive, "The matrix fits a tree exactly. Return that tree.", "Take off one leaf, using its limb length. Solve the smaller problem. Then find the point on the path where the leaf belongs.", "O(n³)", valid=_fits(0))
def additive_phylogeny(n, D):
    def build(n):
        if n == 2: t = {}; _join(t, 0, 1, D[0][1]); return t
        j = n - 1; limb = limb_length(n, j, D)
        i, k = next((i, k) for i in range(j) for k in range(i) if D[i][j] + D[j][k] - D[i][k] == 2 * limb)            # j hangs on the path from i to k
        t = build(n - 1); x = D[i][j] - limb; u, walked = i, 0
        way = tree_path(t, i, k)
        for v in way[1:]:
            if walked + t[u][v] > x: break
            walked += t[u][v]; u = v
        if walked < x:                                                         # split the edge u-v at the right distance
            new, w = max(max(t), len(D) - 1) + 1, t[u].pop(v); t[v].pop(u); _join(t, u, new, x - walked); _join(t, new, v, w - (x - walked)); u = new
        _join(t, j, u, limb); return t
    return build(n)


def tree_path(t, a, b, parent=None):
    if a == b: return [a]
    for v in t[a]:
        if v != parent and (p := tree_path(t, v, b, a)): return [a] + p
    return None


@problem("BA7D", _read_matrix, tree_text, _noisy, "UPGMA: join the two closest clusters again and again. The new node sits at half their distance. Return the tree.",
         "Average distances with the cluster sizes as weights. Branch length = height of the parent - height of the child.", "O(n³)", valid=_fits(0.01))
def upgma(n, D):
    d = {(i, j): D[i][j] for i in range(n) for j in range(n) if i != j}; size, height, t = dict.fromkeys(range(n), 1), dict.fromkeys(range(n), 0.0), {}
    for new in range(n, 2 * n - 1):
        a, b = min(((i, j) for i in size for j in size if i < j), key=d.get); height[new] = d[a, b] / 2
        for c in (a, b): _join(t, c, new, height[new] - height[c])
        for m in size:
            if m not in (a, b): d[new, m] = d[m, new] = (d[a, m] * size[a] + d[b, m] * size[b]) / (size[a] + size[b])
        size[new] = size.pop(a) + size.pop(b)
    return t


@problem("BA7E", _read_matrix, tree_text, _noisy, "Neighbor joining. Return the tree. Branches may come out negative when the data do not fit a tree.",
         "Join the pair with the smallest (n - 2)·D[i][j] - total(i) - total(j), which corrects for leaves that are far from everything.", "O(n³)", valid=_fits(0.01))
def neighbor_joining(n, D):
    d = {(i, j): float(D[i][j]) for i in range(n) for j in range(n)}; live, t, new = list(range(n)), {}, n
    while len(live) > 2:
        m = len(live); total = {i: sum(d[i, k] for k in live) for i in live}
        i, j = min(((i, j) for a, i in enumerate(live) for j in live[a + 1:]), key=lambda p: (m - 2) * d[p] - total[p[0]] - total[p[1]])
        shift = (total[i] - total[j]) / (m - 2); _join(t, i, new, (d[i, j] + shift) / 2); _join(t, j, new, (d[i, j] - shift) / 2)
        live = [k for k in live if k not in (i, j)]; d[new, new] = 0.0
        for k in live: d[new, k] = d[k, new] = (d[i, k] + d[j, k] - d[i, j]) / 2
        live.append(new); new += 1
    _join(t, *live, d[live[0], live[1]]); return t


# ---------------------------------------------------------------- parsimony
def _read_labelled(text):
    """Leaves become 0 … n-1 in the order in which they appear, with their strings kept apart."""
    n, *rest = lines_of(text); n = int(n); edges, leaves = [], []
    for l in rest:
        u, v = (x.strip() for x in l.split("->"))
        if not u.isdigit(): continue                                              # the same edge, seen from the leaf
        if v.isdigit(): edges.append((int(u), int(v)))
        else: leaves.append(v); edges.append((int(u), len(leaves) - 1))
    return n, edges, leaves


def _labelled(rooted):
    def make(r, n):
        m = 4 * n if rooted else 3 + n; t = _random_tree(r, m); base = dna(r, 6 + n); leaf = lambda: "".join(c if r.random() < 0.6 else r.choice("ACGT") for c in base)
        if rooted:
            live = list(range(m)); names = [leaf() for _ in range(m)]; out = []; new = m
            while len(live) > 1: r.shuffle(live); a, b = live.pop(), live.pop(); out += [f"{new}->{names[c] if c < m else c}" for c in (a, b)]; live.append(new); new += 1
            return f"{m}\n" + "\n".join(out)
        names = [leaf() for _ in range(m)]; show = lambda u: names[u] if u < m else u
        return f"{m}\n" + "\n".join(f"{show(u)}->{show(v)}" for u in t for v in t[u])
    return make


def differences(a, b): return sum(x != y for x, y in zip(a, b))


def _labels_ok(args, x, ref):
    n, edges, leaves = args; score, s = x; pairs = {tuple(sorted(e)) for e in edges}
    return score == ref[0] == sum(differences(s[u], s[v]) for u, v in pairs) and all(s[i] == leaves[i] for i in range(n)) and all(len(v) == len(leaves[0]) for v in s.values())


def _labels_text(x, args):
    score, s = x; pairs = sorted({tuple(sorted(e)) for e in args[1]})
    return "\n".join([str(score)] + [f"{s[a]}->{s[b]}:{differences(s[a], s[b])}" for u, v in pairs for a, b in ((u, v), (v, u))])


def _sankoff(children, root, leaves):
    """For one tree: the smallest number of changes, and a string for every node."""
    order, stack = [], [root]
    while stack: u = stack.pop(); order.append(u); stack += children.get(u, [])
    total, label = 0, {u: "" for u in order}
    for site in range(len(leaves[0])):
        cost, choice = {}, {}
        for u in reversed(order):                                                  # leaves first
            if u not in children: cost[u] = {c: 0 if leaves[u][site] == c else float("inf") for c in "ACGT"}
            else: cost[u] = {c: sum(min(cost[v][b] + (b != c) for b in "ACGT") for v in children[u]) for c in "ACGT"}
        for u in order:                                                            # then back down from the root
            if u == root: choice[u] = min("ACGT", key=cost[u].get); total += cost[u][choice[u]]
            for v in children.get(u, []): choice[v] = min("ACGT", key=lambda b: cost[v][b] + (b != choice[u]))
            label[u] += choice[u]
    return total, label


@problem("BA7F", _read_labelled, _labels_text, _labelled(True), "`edges` are (parent, child) pairs of a rooted tree, `leaves[i]` is the string at leaf i. Return (fewest changes, {node: string}) for all nodes.",
         "Each site is independent. From the leaves up, compute the cost of each letter at each node. From the root down, choose.", "O(nodes · length · 16)", valid=_labels_ok)
def small_parsimony(n, edges, leaves):
    children = defaultdict(list)
    for u, v in edges: children[u].append(v)
    root = (set(children) - {v for _, v in edges}).pop()
    return _sankoff(children, root, leaves)


@problem("BA7G", _read_labelled, _labels_text, _labelled(False), "The same for an unrooted tree. `edges` may hold an edge in both directions.",
         "Put a root on any edge, solve BA7F, then remove the root again. The number of changes does not depend on the edge.", "O(nodes · length · 16)", valid=_labels_ok)
def unrooted_parsimony(n, edges, leaves):
    near = defaultdict(set)
    for u, v in edges: near[u].add(v); near[v].add(u)
    a = max(near); b = next(iter(near[a])); root = max(near) + 1; children = {root: [a, b]}; stack = [(a, b), (b, a)]
    while stack:
        u, parent = stack.pop(); kids = [v for v in near[u] if v != parent]
        if kids: children[u] = kids; stack += [(v, u) for v in kids]
    total, label = _sankoff(children, root, leaves); del label[root]
    return total, label
