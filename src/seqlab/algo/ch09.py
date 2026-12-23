"""Chapter 9: how do we locate disease-causing mutations? Suffix trees, suffix arrays and the Burrows-Wheeler transform."""
from bisect import bisect_left

import numpy as np

from .core import any_order, dna, lines_of, num, problem, rows, words


# ---------------------------------------------------------------- tries
def _strings(r, n): return sorted({dna(r, r.randint(2, 5)) for _ in range(3 + 2 * n)})


def _same_trie(args, x, ref):
    """Same words from the root, and no node with two equal letters. Node numbers are free."""
    kids = {}
    for u, v, c in x: kids.setdefault(u, []).append((c, v))
    root = ({u for u, _, _ in x} - {v for _, v, _ in x}).pop()
    if any(len({c for c, _ in k}) < len(k) for k in kids.values()): return False
    spelled, stack = set(), [(root, "")]
    while stack:
        u, s = stack.pop(); spelled.add(s); stack += [(v, s + c) for c, v in kids.get(u, [])]
    return len(x) == len(ref) and spelled == {p[:i] for p in args[0] for i in range(len(p) + 1)}


@problem("BA9A", "*s", lambda es: "\n".join(f"{u}->{v}:{c}" for u, v, c in es), lambda r, n: "\n".join(_strings(r, n)),
         "Build the trie of the patterns. Return its edges as (from, to, letter). The root is 1. Number the other nodes as you like.",
         "Walk each pattern from the root. Add a node only where the letter is missing.", "O(total length)", valid=_same_trie)
def trie(patterns):
    kids, edges = {1: {}}, []
    for p in patterns:
        u = 1
        for c in p:
            if c not in kids[u]: v = len(kids) + 1; kids[u][c] = v; kids[v] = {}; edges.append((u, v, c))
            u = kids[u][c]
    return edges


def _text_patterns(r, n): return dna(r, 50 * n) + "\n" + "\n".join(_strings(r, n))


@problem("BA9B", "s *s", words, _text_patterns, "Return all positions in `text` where any pattern starts.",
         "At each position, walk down the trie as far as the text allows. Reaching the end of a pattern is a hit.", "O(n · longest pattern)", lambda a, b: any_order(set(a), set(b)))
def trie_matching(text, patterns):
    root = {}
    for p in patterns:
        u = root
        for c in p: u = u.setdefault(c, {})
        u["end"] = True
    hits = []
    for i in range(len(text)):
        u, j = root, i
        while "end" not in u and j < len(text) and text[j] in u: u = u[text[j]]; j += 1
        if "end" in u: hits.append(i)
    return hits


# ---------------------------------------------------------------- suffix arrays
@problem("BA9G", "s", lambda x: ", ".join(map(str, x)), lambda r, n: dna(r, 20 * n) + "$", "Return the start positions of all suffixes of `text`, in alphabetical order of the suffixes. $ sorts first.",
         "sorted(range(n), key=lambda i: text[i:]) is correct but copies a lot. Prefix doubling ranks by 1, 2, 4, 8 … letters, each time from the ranks before.", "O(n log² n)")
def suffix_array(text):
    rank, step = np.frombuffer(text.encode(), np.uint8).astype(np.int64), 1
    while True:
        second = np.r_[rank[step:] + 1, np.zeros(min(step, len(text)), np.int64)]                # rank of the next `step` letters, 0 past the end
        order = np.lexsort((second, rank)); a, b = rank[order], second[order]
        new = np.empty_like(rank); new[order] = np.r_[0, np.cumsum((a[1:] != a[:-1]) | (b[1:] != b[:-1]))]
        if new.max() == len(text) - 1: return order.tolist()
        rank, step = new, 2 * step


def lcp_array(text, sa):
    """Letters shared by each suffix and the one before it in the array (Kasai's algorithm, O(n))."""
    n, at, lcp, h = len(text), [0] * len(text), [0] * len(text), 0
    for i, s in enumerate(sa): at[s] = i
    for s in range(n):
        if at[s]:
            p = sa[at[s] - 1]
            while s + h < n and p + h < n and text[s + h] == text[p + h]: h += 1
            lcp[at[s]] = h; h = max(h - 1, 0)
        else: h = 0
    return lcp


@problem("BA9R", "s I I", rows, lambda r, n: (lambda t: (lambda sa: f"{t}\n{', '.join(map(str, sa))}\n{', '.join(map(str, lcp_array(t, sa)))}")(suffix_array(t)))(dna(r, 12 * n) + "$"),
         "Return the edge labels of the suffix tree of `text`, given its suffix array and LCP array.",
         "Add suffixes in sorted order. Each new one leaves the previous path at depth lcp[i]. A stack holds that path.", "O(n)", any_order)
def suffix_tree_from_array(text, sa, lcp):
    labels, path = [], [0]                                                           # string depths along the rightmost path
    last = sa[0]
    for i in range(1, len(sa) + 1):
        depth = lcp[i] if i < len(sa) else 0
        end = len(text) - last; path.append(end)
        while path[-1] > depth:                                                      # these edges can no longer branch
            low = path.pop(); top = max(path[-1], depth); labels.append(text[last + top:last + low])
            if path[-1] < depth: path.append(depth)
        if i < len(sa): last = sa[i]
    return labels


@problem("BA9C", "s", rows, lambda r, n: dna(r, 12 * n) + "$", "Return the labels of all edges of the suffix tree of `text`, in any order.",
         "Insert suffixes one by one and split edges where they part, or go through the suffix array (BA9R).", "O(n log² n) this way", any_order)
def suffix_tree(text):
    sa = suffix_array(text); return suffix_tree_from_array(text, sa, lcp_array(text, sa))


@problem("BA9D", "s", str, lambda r, n: dna(r, 30 * n), "Return a longest substring that occurs at least twice in `text`.", "It is the deepest branching node of the suffix tree, or the largest value of the LCP array.", "O(n log² n)",
         valid=lambda a, x, ref: len(x) == len(ref) and a[0].find(x, a[0].find(x) + 1) > 0)
def longest_repeat(text):
    t = text + "$"; sa = suffix_array(t); lcp = lcp_array(t, sa); i = max(range(len(t)), key=lcp.__getitem__)
    return t[sa[i]:sa[i] + lcp[i]]


def _two(r, n): core = dna(r, 5); return "\n".join(dna(r, 12 * n) + core + dna(r, 12 * n) for _ in range(2))


@problem("BA9E", "s s", str, _two, "Return a longest substring that occurs in both strings.", "Join the texts with a separator. Neighbours in the suffix array that come from different texts compete.", "O(n log² n)",
         valid=lambda a, x, ref: len(x) == len(ref) and x in a[0] and x in a[1])
def longest_shared(a, b):
    t = a + "#" + b + "$"; sa = suffix_array(t); lcp = lcp_array(t, sa); cut = len(a)
    i = max((i for i in range(1, len(t)) if (sa[i] < cut) != (sa[i - 1] < cut)), key=lcp.__getitem__)
    return t[sa[i]:sa[i] + lcp[i]]


@problem("BA9F", "s s", str, _two, "Return a shortest substring of `a` that does not occur in `b`.", "If b has no copy of some word of length k, the answer has length at most k. Try k = 1, 2, 3, …", "O(n k)",
         valid=lambda a, x, ref: len(x) == len(ref) and x in a[0] and x not in a[1])
def shortest_nonshared(a, b):
    for k in range(1, len(a) + 1):
        known = {b[i:i + k] for i in range(len(b) - k + 1)}
        for i in range(len(a) - k + 1):
            if a[i:i + k] not in known: return a[i:i + k]


def suffix_range(text, sa, pattern):
    """Suffixes that start with the pattern form one block of the sorted array: find its two ends by halving."""
    prefix = lambda i: text[i:i + len(pattern)]
    lo = bisect_left(sa, pattern, key=prefix)
    hi = bisect_left(sa, True, lo=lo, key=lambda i: prefix(i) > pattern)
    return lo, hi


@problem("BA9H", "s *s", words, _text_patterns, "Return all positions in `text` where a pattern starts, using the suffix array.",
         "Two binary searches per pattern: the first suffix not smaller than it, and the first that is larger.", "O(n log² n + patterns · k log n)", lambda a, b: any_order(set(a), set(b)))
def match_with_suffix_array(text, patterns):
    sa = suffix_array(text); hits = []
    for p in patterns: lo, hi = suffix_range(text, sa, p); hits += sa[lo:hi]
    return sorted(hits)


# ---------------------------------------------------------------- Burrows-Wheeler transform
@problem("BA9I", "s", str, lambda r, n: dna(r, 20 * n) + "$", "Return the Burrows-Wheeler transform of `text`, which ends in $.", "Sort all rotations and take the last column. It is the letter in front of each suffix in the suffix array.", "O(n log² n)")
def bwt(text):
    return "".join(text[i - 1] for i in suffix_array(text))


def last_to_first_map(transform):
    """Row of each last-column letter in the first column. A stable sort keeps equal letters in the same order."""
    order = sorted(range(len(transform)), key=transform.__getitem__); lf = [0] * len(transform)
    for first, last in enumerate(order): lf[last] = first
    return lf


@problem("BA9J", "s", str, lambda r, n: bwt(dna(r, 20 * n) + "$"), "Return the text whose Burrows-Wheeler transform is `transform`.", "The i-th A in the last column is the i-th A in the first. Hop from row to row and read the text backwards.", "O(n log n)")
def inverse_bwt(transform):
    lf = last_to_first_map(transform); row, out = 0, []
    for _ in range(len(transform) - 1): out.append(transform[row]); row = lf[row]
    return "".join(reversed(out)) + "$"


@problem("BA9K", "s i", num, lambda r, n: f"{bwt(dna(r, 20 * n) + '$')}\n{r.randrange(20 * n)}", "Return the row of the first column that holds the same letter of the text as row `i` of the last column.",
         "Count smaller letters in the whole transform, plus equal letters above row i.", "O(n)")
def last_to_first(transform, i):
    c = transform[i]; return sum(x < c for x in transform) + transform[:i].count(c)


def _bw(r, n): return bwt(dna(r, 60 * n) + "$") + "\n" + " ".join(dna(r, r.randint(2, 4)) for _ in range(3 + n))


@problem("BA9L", "s W", words, _bw, "For each pattern, return how often it occurs in the text behind `transform`. Do not rebuild the text.",
         "Keep a block of rows [top, bottom]. Read the pattern from its last letter, and jump with the last-to-first map each time.", "O(k · n) per pattern")
def bw_matching(transform, patterns):
    lf, out = last_to_first_map(transform), []
    for p in patterns:
        top, bottom = 0, len(transform) - 1
        for c in reversed(p):
            hit = [i for i in range(top, bottom + 1) if transform[i] == c]
            if not hit: top, bottom = 1, 0; break
            top, bottom = lf[hit[0]], lf[hit[-1]]
        out.append(bottom - top + 1)
    return out


def rank_tables(transform):
    """first[c]: rows that start with a smaller letter. count[c][i]: copies of c among the first i letters of the transform."""
    letters = np.frombuffer(transform.encode(), np.uint8); symbols = sorted(set(transform)); first, at = {}, 0
    count = {c: np.r_[0, np.cumsum(letters == ord(c))].tolist() for c in symbols}
    for c in symbols: first[c] = at; at += count[c][-1]
    return first, count


def backward_search(first, count, n, pattern):
    top, bottom = 0, n                                                               # half open: rows top … bottom - 1
    for c in reversed(pattern):
        if c not in first: return 0, 0
        top, bottom = first[c] + count[c][top], first[c] + count[c][bottom]
        if top >= bottom: return 0, 0
    return top, bottom


@problem("BA9M", "s W", words, _bw, "The same counts, faster: replace the scan of the block by two table look-ups per letter.",
         "top = first[c] + count[c][top], and the same for bottom. This is the core of BWA and bowtie2.", "O(n) once, then O(k) per pattern")
def better_bw_matching(transform, patterns):
    first, count = rank_tables(transform); out = []
    for p in patterns: top, bottom = backward_search(first, count, len(transform), p); out.append(bottom - top)
    return out


@problem("BA9N", "s *s", words, _text_patterns, "Return all positions of the patterns with BWT, rank tables and suffix array.", "BA9M gives a block of rows. The suffix array turns rows into positions.", "O(k + hits) per pattern", lambda a, b: any_order(set(a), set(b)))
def match_with_bwt(text, patterns):
    t = text + "$"; sa = suffix_array(t); first, count = rank_tables("".join(t[i - 1] for i in sa)); hits = []
    for p in patterns: top, bottom = backward_search(first, count, len(t), p); hits += sa[top:bottom]
    return sorted(hits)


@problem("BA9O", "s W i", words, lambda r, n: f"{dna(r, 60 * n)}\n{' '.join(dna(r, r.randint(5, 7)) for _ in range(3 + n))}\n{r.randint(1, 2)}", "Return all positions where a pattern occurs with at most `d` mismatches.",
         "Cut the pattern into d + 1 pieces. At least one piece must match exactly. Find it, then check the rest.", "exact search, plus O(k) per candidate", lambda a, b: any_order(set(a), set(b)))
def approximate_match_with_bwt(text, patterns, d):
    t = text + "$"; sa = suffix_array(t); first, count = rank_tables("".join(t[i - 1] for i in sa)); hits = []
    for p in patterns:
        k = len(p); cuts = [k * i // (d + 1) for i in range(d + 2)]; starts = set()
        for a, b in zip(cuts, cuts[1:]): top, bottom = backward_search(first, count, len(t), p[a:b]); starts |= {i - a for i in sa[top:bottom]}
        hits += [s for s in starts if 0 <= s <= len(text) - k and sum(x != y for x, y in zip(p, text[s:s + k])) <= d]
    return sorted(hits)


def _read_colors(text):
    kids, colors = {}, {}
    for l in lines_of(text):
        if "->" in l: u, v = l.split("->"); kids[int(u)] = [int(x) for x in v.split(",")] if "{" not in v else []
        elif ":" in l: u, c = l.split(":"); colors[int(u)] = c.strip()
    return kids, colors


def _color_tree(r, n):
    m = 5 + 5 * n; kids = {i: [] for i in range(m)}
    for i in range(1, m): kids[r.randrange(i)].append(i)
    return "\n".join(f"{u} -> {','.join(map(str, v)) or '{}'}" for u, v in kids.items()) + "\n-\n" + "\n".join(f"{u}: {r.choice(['red', 'blue'])}" for u, v in kids.items() if not v)


@problem("BA9P", _read_colors, lambda d: "\n".join(f"{u}: {c}" for u, c in sorted(d.items())), _color_tree, "Leaves are red or blue. A node takes the colour of its children if they agree, and purple otherwise. Return {node: colour} for all nodes.",
         "Work from the leaves up. Purple nodes of a joint suffix tree spell substrings shared by both texts.", "O(nodes)")
def tree_coloring(children, colors):
    done, stack = dict(colors), list(children)
    while stack:
        u = stack.pop()
        if u in done: continue
        todo = [v for v in children[u] if v not in done]
        if todo: stack += [u, *todo]
        else: seen = {done[v] for v in children[u]}; done[u] = seen.pop() if len(seen) == 1 else "purple"
    return done


@problem("BA9Q", "s i", lambda ps: "\n".join(f"{i},{s}" for i, s in ps), lambda r, n: f"{dna(r, 20 * n)}$\n{r.randint(2, 5)}", "Return the pairs (row, suffix array entry) for all entries that are multiples of `K`.",
         "Real indexes store only these. The rest are found by hopping back with the last-to-first map until a stored row is hit.", "O(n log² n)")
def partial_suffix_array(text, K):
    return [(i, s) for i, s in enumerate(suffix_array(text)) if s % K == 0]
