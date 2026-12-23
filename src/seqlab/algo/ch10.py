"""Chapter 10: why have biologists still not developed an HIV vaccine? Hidden Markov models.

Transition and emission tables are nested dictionaries: transition[from_state][to_state], emission[state][symbol]."""
import math

from .core import close, num, problem, words


def blocks(text):
    """Parts of a dataset between lines of dashes. A table keeps its header line."""
    out = [[]]
    for l in text.strip("\r\n").splitlines():
        if set(l.strip()) == {"-"} and len(l.strip()) >= 8: out.append([])
        elif l.strip(): out[-1].append(l)
    return out


def table(ls): cols = ls[0].split(); return {(r := l.split())[0]: dict(zip(cols, map(float, r[1:]))) for l in ls[1:]}
def table_text(t): cols = list(next(iter(t.values()))); return "\t" + "\t".join(cols) + "\n" + "\n".join(u + "\t" + "\t".join(f"{t[u].get(c, 0):.3f}".rstrip("0").rstrip(".") for c in cols) for u in t)
def two_tables(x): return table_text(x[0]) + "\n--------\n" + table_text(x[1])


def _rows(r, names, cols):
    out = {}
    for u in names: w = [r.randint(1, 20) for _ in cols]; out[u] = {c: round(x / sum(w), 3) for c, x in zip(cols, w)}
    return out


def _hmm(r, n):
    S, A = list("ABCD"[:2 + n % 3]), list("xyz"); return S, A, _rows(r, S, S), _rows(r, S, A)


def _dataset(*parts): return "\n--------\n".join(parts)
def _seq(r, letters, n): return "".join(r.choice(letters) for _ in range(n))
def _full(r, n, length=10):
    S, A, T, E = _hmm(r, n); return _dataset(_seq(r, A, length * n), " ".join(A), " ".join(S), table_text(T), table_text(E))
def _read_full(text): x, a, s, t, e = blocks(text); return x[0].strip(), a[0].split(), s[0].split(), table(t), table(e)


@problem("BA10A", lambda t: (lambda p, s, m: (p[0].strip(), s[0].split(), table(m)))(*blocks(t)), num, lambda r, n: (lambda S, A, T, E: _dataset(_seq(r, S, 10 * n), " ".join(S), table_text(T)))(*_hmm(r, n)),
         "Return the probability of a path of hidden states. All states are equally likely at the start.", "1/number of states, times one transition per step.", "O(n)")
def path_probability(path, states, transition):
    return math.prod((transition[a][b] for a, b in zip(path, path[1:])), start=1 / len(states))


@problem("BA10B", lambda t: (lambda x, a, p, s, e: (x[0].strip(), a[0].split(), p[0].strip(), s[0].split(), table(e)))(*blocks(t)), num,
         lambda r, n: (lambda S, A, T, E: _dataset(_seq(r, A, 10 * n), " ".join(A), _seq(r, S, 10 * n), " ".join(S), table_text(E)))(*_hmm(r, n)),
         "Return the probability of emitting `x` when the hidden path is known.", "One emission per position.", "O(n)")
def emission_probability(x, alphabet, path, states, emission):
    return math.prod(emission[s][c] for s, c in zip(path, x))


def _log(p): return math.log(p) if p > 0 else -math.inf
def _joint(a, path): x, _, S, T, E = a; return sum(_log(T[p][q]) for p, q in zip(path, path[1:])) + sum(_log(E[s][c]) for s, c in zip(path, x))


@problem("BA10C", _read_full, str, _full, "Viterbi: return a most probable path of hidden states for `x`.", "The best path to state k at step i passes through the best path to some state at step i - 1. Add logarithms, or the numbers vanish.", "O(n · states²)",
         valid=lambda a, p, ref: len(p) == len(a[0]) and _joint(a, p) >= _joint(a, ref) - 1e-6)
def viterbi(x, alphabet, states, transition, emission):
    score, back = {s: _log(emission[s][x[0]]) for s in states}, []
    for c in x[1:]:
        choice = {s: max(states, key=lambda p: score[p] + _log(transition[p][s])) for s in states}; back.append(choice)
        score = {s: score[choice[s]] + _log(transition[choice[s]][s]) + _log(emission[s][c]) for s in states}
    path = [max(states, key=score.get)]
    for choice in reversed(back): path.append(choice[path[-1]])
    return "".join(reversed(path))


@problem("BA10D", _read_full, num, _full, "Return the probability that the model emits `x`, over all hidden paths.", "Viterbi with the maximum replaced by a sum.", "O(n · states²)")
def outcome_likelihood(x, alphabet, states, transition, emission):
    f = {s: emission[s][x[0]] / len(states) for s in states}
    for c in x[1:]: f = {s: emission[s][c] * sum(f[p] * transition[p][s] for p in states) for s in states}
    return sum(f.values())


# ---------------------------------------------------------------- profile HMMs
def _alignment(r, n):
    base = _seq(r, "ABCDE", 5 + 2 * n); return "\n".join("".join("-" if r.random() < 0.2 else c if r.random() < 0.7 else r.choice("ABCDE") for c in base) for _ in range(4 + n))


def profile_states(m): return ["S", "I0", *(f"{k}{i}" for i in range(1, m + 1) for k in "MDI"), "E"]


def allowed(state, m):
    """States that can follow in a profile HMM: match or delete in the next column, or insert in this one."""
    i = 0 if state == "S" else int(state[1:]); return [f"I{i}", *([f"M{i + 1}", f"D{i + 1}"] if i < m else ["E"])]


def _profile(theta, alphabet, alignment, pseudo):
    keep = [sum(c == "-" for c in col) / len(col) < theta for col in zip(*alignment)]; m = sum(keep); states = profile_states(m)
    T, E = {s: dict.fromkeys(states, 0.0) for s in states}, {s: dict.fromkeys(alphabet, 0.0) for s in states}
    for row in alignment:
        state, i = "S", 0
        for c, k in zip(row, keep):
            if k: i += 1; new = f"{'D' if c == '-' else 'M'}{i}"
            elif c != "-": new = f"I{i}"
            else: continue                                                          # a gap in an insertion column leaves no trace
            T[state][new] += 1; state = new
            if c != "-": E[state][c] += 1
        T[state]["E"] += 1
    for s in states[:-1]:
        normalise(T[s], allowed(s, m), pseudo)
        if s[0] in "MI": normalise(E[s], alphabet, pseudo)
    return T, E


def normalise(row, keys, pseudo=0.0):
    """Counts to frequencies. Then add the pseudocount and scale again."""
    total = sum(row.values())
    for k in keys: row[k] = (row[k] / total if total else 0.0) + pseudo
    total = sum(row[k] for k in keys)
    if total:
        for k in keys: row[k] /= total


@problem("BA10E", lambda t: (lambda h, a, al: (float(h[0]), a[0].split(), [l.strip() for l in al]))(*blocks(t)), two_tables, lambda r, n: _dataset("0.35", "A B C D E", _alignment(r, n)),
         "Turn an alignment into a profile HMM. Columns with a gap fraction of `theta` or more are insertions. Return (transition, emission) with states S, I0, M1, D1, I1, …, E.",
         "Trace each row of the alignment as a path of states. Count, then divide each row by its total. Rows without counts stay 0.", "O(rows · columns)", lambda a, b: close(a, b, 5e-3))
def profile_hmm(theta, alphabet, alignment):
    return _profile(theta, alphabet, alignment, 0.0)


@problem("BA10F", lambda t: (lambda h, a, al: (*map(float, h[0].split()), a[0].split(), [l.strip() for l in al]))(*blocks(t)), two_tables, lambda r, n: _dataset("0.35 0.01", "A B C D E", _alignment(r, n)),
         "As BA10E, then add the pseudocount `sigma` to every possible transition and emission, and scale each row to 1 again.",
         "Add sigma to the frequencies, not to the counts. Transitions that the diagram forbids stay 0.", "O(rows · columns)", lambda a, b: close(a, b, 5e-3))
def profile_hmm_pseudocounts(theta, sigma, alphabet, alignment):
    return _profile(theta, alphabet, alignment, sigma)


def _profile_joint(a, path):
    x, theta, sigma, A, al = a; T, E = _profile(theta, A, al, sigma); i, total, state = 0, 0.0, "S"
    for s in path:
        total += _log(T[state][s]); state = s
        if s[0] != "D": total += _log(E[s][x[i]]); i += 1
    return total + _log(T[state]["E"]) if i == len(x) else -math.inf


@problem("BA10G", lambda t: (lambda x, h, a, al: (x[0].strip(), *map(float, h[0].split()), a[0].split(), [l.strip() for l in al]))(*blocks(t)), words,
         lambda r, n: _dataset(_seq(r, "ABCDE", 4 + 2 * n), "0.35 0.01", "A B C D E", _alignment(r, n)), "Align `x` to the profile HMM of BA10F. Return the most probable path as a list of states, without S and E.",
         "Viterbi, but delete states emit nothing. They stay in the same column of the table, so fill them in order of their number.", "O(len(x) · columns)",
         valid=lambda a, p, ref: _profile_joint(a, p) >= _profile_joint(a, ref) - 1e-6)
def align_to_profile(x, theta, sigma, alphabet, alignment):
    T, E = _profile(theta, alphabet, alignment, sigma); states = list(T); best, back = {(0, "S"): 0.0}, {}
    for i in range(len(x) + 1):
        for s in states[1:]:                                                        # S and E are the ends, D1 comes before D2
            j = i if s[0] in "DE" else i - 1                                        # letters read before entering s
            if j < 0 or (s == "E" and i < len(x)): continue
            before = [(best[j, p] + _log(T[p][s]), p) for p in states if (j, p) in best and T[p][s] > 0]
            if before:
                v, p = max(before)
                best[i, s] = v + (_log(E[s][x[i - 1]]) if s[0] in "MI" else 0.0); back[i, s] = (j, p)
    path, at = [], back[len(x), "E"]
    while at[1] != "S": path.append(at[1]); at = back[at]
    return path[::-1]


# ---------------------------------------------------------------- learning the parameters
def _estimate(x, alphabet, path, states):
    T, E = {s: dict.fromkeys(states, 0.0) for s in states}, {s: dict.fromkeys(alphabet, 0.0) for s in states}
    for a, b in zip(path, path[1:]): T[a][b] += 1
    for s, c in zip(path, x): E[s][c] += 1
    for t in (T, E):
        for row in t.values():
            total = sum(row.values())
            for k in row: row[k] = row[k] / total if total else 1 / len(row)
    return T, E


@problem("BA10H", lambda t: (lambda x, a, p, s: (x[0].strip(), a[0].split(), p[0].strip(), s[0].split()))(*blocks(t)), two_tables,
         lambda r, n: (lambda S, A, T, E: _dataset(_seq(r, A, 12 * n), " ".join(A), _seq(r, S, 12 * n), " ".join(S)))(*_hmm(r, n)), "Both the symbols and the hidden path are known. Return the most likely (transition, emission).",
         "Count and divide. A state that never occurs gets equal probabilities.", "O(n)", lambda a, b: close(a, b, 5e-3))
def estimate_parameters(x, alphabet, path, states):
    return _estimate(x, alphabet, path, states)


def _learning(r, n): return _dataset(str(2 + 2 * n), _full(r, n, 25))
def _read_learning(text): first, rest = text.split("--------", 1); return int(first), *_read_full(rest)


@problem("BA10I", _read_learning, two_tables, _learning, "Viterbi learning: `steps` times, find the best path, then re-estimate the parameters from it.", "BA10C, then BA10H, in a loop.", "O(steps · n · states²)", lambda a, b: close(a, b, 5e-3))
def viterbi_learning(steps, x, alphabet, states, transition, emission):
    for _ in range(steps): transition, emission = _estimate(x, alphabet, viterbi(x, alphabet, states, transition, emission), states)
    return transition, emission


def forward_backward(x, states, T, E):
    """Scaled so that nothing vanishes. Returns P(state at i | x) and P(states at i and i+1 | x)."""
    f, scale = [], []
    for i, c in enumerate(x):
        row = {s: E[s][c] * (sum(f[-1][p] * T[p][s] for p in states) if i else 1 / len(states)) for s in states}; z = sum(row.values())
        f.append({s: v / z for s, v in row.items()}); scale.append(z)
    b = [dict.fromkeys(states, 1.0)]
    for i in range(len(x) - 1, 0, -1): b.append({s: sum(T[s][q] * E[q][x[i]] * b[-1][q] for q in states) / scale[i] for s in states})
    b.reverse()
    node = [{s: f[i][s] * b[i][s] for s in states} for i in range(len(x))]
    edge = [{(p, q): f[i][p] * T[p][q] * E[q][x[i + 1]] * b[i + 1][q] / scale[i + 1] for p in states for q in states} for i in range(len(x) - 1)]
    return node, edge


@problem("BA10J", _read_full, lambda m, a: "\t".join(a[2]) + "\n" + "\n".join("\t".join(f"{v:.4f}" for v in row) for row in m), _full, "Return, for each position, the probability of each state given all of `x`: a list of rows in the order of `states`.",
         "Forward × backward / total. The backward pass is the forward pass from the other end.", "O(n · states²)")
def soft_decoding(x, alphabet, states, transition, emission):
    return [[row[s] for s in states] for row in forward_backward(x, states, transition, emission)[0]]


@problem("BA10K", _read_learning, two_tables, _learning, "Baum-Welch: as BA10I, but count with probabilities instead of one best path.", "Expected transitions are sums of the edge probabilities, expected emissions sums of the node probabilities.", "O(steps · n · states²)", lambda a, b: close(a, b, 5e-3))
def baum_welch(steps, x, alphabet, states, transition, emission):
    for _ in range(steps):
        node, edge = forward_backward(x, states, transition, emission)
        transition = {p: {q: sum(e[p, q] for e in edge) for q in states} for p in states}
        emission = {s: {c: sum(v[s] for v, y in zip(node, x) if y == c) for c in alphabet} for s in states}
        for t in (transition, emission):
            for row in t.values(): total = sum(row.values()); row.update({k: v / total for k, v in row.items()})
    return transition, emission
