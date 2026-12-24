"""A10: hidden Markov models on sequences too long for plain probabilities."""
import numpy as np

from .core import cases, project
from .a01 import genome

P = project("A10", "Decode a hidden Markov model on a real genome",
            "Write the three algorithms of a hidden Markov model so that they survive 20,000 observations: the most probable path, the likelihood of the data, and the probability of each state at each position. "
            "The model has an AT-rich and a GC-rich state and reads a piece of a bacterial genome.", "A10_hidden_markov_models")

START = np.array([0.5, 0.5]); TRANS = np.array([[0.999, 0.001], [0.002, 0.998]]); EMIT = np.array([[0.34, 0.16, 0.16, 0.34], [0.26, 0.24, 0.24, 0.26]])      # states: AT-rich, GC-rich; letters A C G T


def encoded(n=20_000, start=600_000): return np.array(["ACGT".index(c) for c in genome()[start:start + n] if c in "ACGT"])


def simulate(n, seed, states=3, letters=4):
    r = np.random.default_rng(seed); start = r.dirichlet(np.ones(states)); trans = r.dirichlet(np.ones(states), states) * 0.2 + np.eye(states) * 0.8; emit = r.dirichlet(np.ones(letters), states)
    z = r.choice(states, p=start); obs = []
    for _ in range(n): obs.append(r.choice(letters, p=emit[z])); z = r.choice(states, p=trans[z])
    return np.array(obs), start, trans, emit


def _inputs(): return [(np.array([0, 1, 0, 2]), np.array([0.6, 0.4]), np.array([[0.7, 0.3], [0.4, 0.6]]), np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])), simulate(50, 1), simulate(3000, 2, 4, 6), (encoded(), START, TRANS, EMIT)]


def path_log_probability(path, obs, start, trans, emit):
    with np.errstate(divide="ignore"):
        path = np.asarray(path); return float(np.log(start[path[0]]) + np.log(trans[path[:-1], path[1:]]).sum() + np.log(emit[path, obs]).sum())


def _viterbi_ok(fn):
    for n, args in enumerate(_inputs(), 1):
        got = np.asarray(fn(*[a.copy() for a in args])); want = path_log_probability(viterbi(*args), *args)
        if got.shape != args[0].shape or got.min() < 0 or got.max() >= len(args[1]): return 0.0, f"Case {n}: return one state number (0 to {len(args[1]) - 1}) for each of the {len(args[0]):,} observations."
        have = path_log_probability(got.astype(int), *args)
        if not have >= want - 1e-6: return 0.0, f"Case {n} ({len(args[0]):,} observations): your path has log probability {have:.3f}; the best path has {want:.3f}."
    return 1.0, "Your paths are as probable as the best ones, up to 20,000 observations."


@P.task(5, "`obs` is an array of observed symbols (integers), `start[k]` the probability of starting in state k, `trans[j][k]` of moving from j to k, `emit[k][s]` of state k emitting symbol s. "
           "Return the most probable sequence of states as a list of integers. Any path with the best probability is accepted. The last case has 20,000 observations: a product of that many probabilities is 0 in floating point.",
        "Add logarithms. Keep, for every state, the best log probability of a path ending there and which state it came from; trace back from the best final state.", _viterbi_ok)
def viterbi(obs, start, trans, emit):
    with np.errstate(divide="ignore"): ls, lt, le = np.log(start), np.log(trans), np.log(emit)
    score = ls + le[:, obs[0]]; back = np.zeros((len(obs), len(start)), int)
    for t in range(1, len(obs)):
        via = score[:, None] + lt; back[t] = via.argmax(0); score = via.max(0) + le[:, obs[t]]
    path = [int(score.argmax())]
    for t in range(len(obs) - 1, 0, -1): path.append(int(back[t, path[-1]]))
    return path[::-1]


@P.task(4, "Return the natural logarithm of the probability of the observations under the model, summed over all paths. For 20,000 observations the probability itself is far below the smallest floating-point number.",
        "The forward algorithm, rescaled at every step: divide the forward vector by its sum and add the logarithm of that sum to a running total.",
        cases(lambda *a: log_likelihood(*a), _inputs, label=lambda a: f"{len(a[0]):,} observations, {len(a[1])} states"))
def log_likelihood(obs, start, trans, emit):
    forward = start * emit[:, obs[0]]; total = 0.0
    for t in range(1, len(obs) + 1):
        scale = forward.sum(); total += np.log(scale); forward = forward / scale
        if t < len(obs): forward = (forward @ trans) * emit[:, obs[t]]
    return float(total)


@P.task(6, "Return an array with one row per observation and one column per state: the probability that the model was in that state at that position, given all the observations. Every row sums to 1.",
        "Forward and backward passes, each rescaled at every step so that the vectors sum to 1. The posterior at a position is forward × backward, renormalised.",
        cases(lambda *a: posterior(*a), _inputs, same=lambda a, b: np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1e-6), label=lambda a: f"{len(a[0]):,} observations, {len(a[1])} states"))
def posterior(obs, start, trans, emit):
    n, k = len(obs), len(start); forward = np.zeros((n, k)); backward = np.ones((n, k))
    forward[0] = start * emit[:, obs[0]]; forward[0] /= forward[0].sum()
    for t in range(1, n): f = (forward[t - 1] @ trans) * emit[:, obs[t]]; forward[t] = f / f.sum()
    for t in range(n - 2, -1, -1): b = trans @ (emit[:, obs[t + 1]] * backward[t + 1]); backward[t] = b / b.sum()
    both = forward * backward; return both / both.sum(1, keepdims=True)
