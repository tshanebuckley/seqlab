"""Practice bench for the Rosalind textbook track: read a dataset, run a solution, check the answer.

A problem is one reference function plus four small facts: how its dataset is laid out, how its answer is
printed, how to invent a random dataset, and how to judge an answer when several are right.
"""
from __future__ import annotations

import inspect
import math
import random
from dataclasses import dataclass
from typing import Callable

PROBLEMS: dict[str, "Problem"] = {}


# ------------------------------------------------------------------ reading datasets
def lines_of(text: str) -> list[str]:
    return [l.strip("\r\n ") for l in text.strip("\r\n ").splitlines() if l.strip("\r\n ")]


def fields(spec: str) -> Callable[[str], tuple]:
    """Build a reader from one code per line. s string, i integer(s), f float(s), I list of integers, F list of floats,
    W list of words. A leading * takes all remaining lines, e.g. "ii *s" is two integers, then any number of strings."""
    one = {"s": lambda l: [l], "I": lambda l: [[int(x) for x in l.replace(",", " ").split()]],
           "F": lambda l: [[float(x) for x in l.split()]], "W": lambda l: [l.split()]}

    def read(text):
        rows, out = lines_of(text), []
        for code in spec.split():
            if code[0] == "*":
                out.append([one[code[1]](l)[0] for l in rows]); rows = []
            elif code[0] in "if":
                out += [(int if c == "i" else float)(x) for c, x in zip(code, rows.pop(0).split(), strict=True)]
            else:
                out += one[code](rows.pop(0))
        return tuple(out)
    return read


# ------------------------------------------------------------------ writing answers
def num(x) -> str:
    return str(x) if isinstance(x, (int, str)) else f"{x:.4f}".rstrip("0").rstrip(".") if abs(x) >= 0.01 or x == 0 else f"{x:.12g}"


def words(xs) -> str: return " ".join(map(num, xs))
def rows(xs) -> str: return "\n".join(map(num, xs))
def matrix(m) -> str: return "\n".join(words(r) for r in m)
def path(xs) -> str: return "->".join(map(str, xs))
def adjacency(g) -> str: return "\n".join(f"{u} -> {','.join(map(str, sorted(g[u])))}" for u in sorted(g) if g[u])


# ------------------------------------------------------------------ comparing answers
def plain(x):
    """Tuples, sets and numpy values as plain Python, so that the container type does not matter."""
    if hasattr(x, "tolist"): x = x.tolist()
    if isinstance(x, dict): return {plain(k) if not isinstance(k, tuple) else k: plain(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)): return sorted(map(plain, x), key=repr)
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x


def close(a, b, tol=2e-3) -> bool:
    a, b = plain(a), plain(b)
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try: return math.isclose(a, b, rel_tol=tol, abs_tol=tol if abs(b) > 0.01 else abs(b) * tol)
        except TypeError: return False
    return a == b


def any_order(a, b) -> bool:
    if isinstance(plain(a), dict): return {k: sorted(v) for k, v in plain(a).items() if v} == {k: sorted(v) for k, v in plain(b).items() if v}
    return sorted(map(repr, plain(a))) == sorted(map(repr, plain(b)))


@dataclass
class Problem:
    id: str
    ask: str
    hint: str
    cost: str
    read: Callable[[str], tuple]
    write: Callable
    make: Callable[[random.Random, int], str]
    solve: Callable
    same: Callable | None = None            # same(answer, reference) when order or rounding is free
    valid: Callable | None = None           # valid(args, answer, reference) when several answers are right

    @property
    def chapter(self) -> int: return int(self.id[2:-1])
    @property
    def url(self) -> str: return f"https://rosalind.info/problems/{self.id.lower()}/"

    @property
    def signature(self) -> str: return f"{self.solve.__name__}{inspect.signature(self.solve)}"

    @property
    def source(self) -> str:
        s = inspect.getsource(self.solve); return s[s.index("def "):]

    def text(self, answer, args) -> str:
        return self.write(answer) if self.write is str or len(inspect.signature(self.write).parameters) == 1 else self.write(answer, args)

    def correct(self, args, answer, reference) -> bool:
        if answer is None and reference is not None: return False
        try: return bool(self.valid(args, answer, reference) if self.valid else (self.same or close)(answer, reference))
        except Exception: return False       # an answer of the wrong shape is a wrong answer

    def stub(self) -> str:
        a, r = self.example()
        shown = "\n".join(f"#   {n} = {short(v)}" for n, v in zip(inspect.signature(self.solve).parameters, a))
        return f"# {self.id}: {self.ask}\n# Example input:\n{shown}\n# Example answer:\n#   {short(r)}\n\ndef {self.signature}:\n    ...\n"

    def example(self):
        args = self.read(self.make(random.Random(7), 1)); return args, self.solve(*fresh(args))


def fresh(args):
    import copy
    return copy.deepcopy(args)


def short(v, n=300) -> str:
    s = repr(plain(v)) if not isinstance(v, str) else repr(v); return s if len(s) <= n else s[:n] + " ..."


def problem(id, read, write, make, ask, hint, cost, same=None, valid=None):
    def add(f):
        PROBLEMS[id] = Problem(id, ask, hint, cost, fields(read) if isinstance(read, str) else read, write, make, f, same, valid); return f
    return add


# ------------------------------------------------------------------ random inputs
def dna(r, n): return "".join(r.choice("ACGT") for _ in range(n))
AMINO = "GASPVTCILNDKQEMHFRYW"
def protein(r, n): return "".join(r.choice(AMINO) for _ in range(n))
def mutate(r, s, rate, alphabet="ACGT"):
    """A copy of s with substitutions, insertions and deletions."""
    out = []
    for c in s:
        x = r.random()
        if x < rate / 3: continue
        out.append(r.choice(alphabet) if x < rate else c)
        if r.random() < rate / 3: out.append(r.choice(alphabet))
    return "".join(out) or s[0]
