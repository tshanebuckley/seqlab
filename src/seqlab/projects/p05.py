"""P05: a workflow engine in miniature."""
import hashlib
import json
import tempfile
from pathlib import Path

from .core import cases, project

P = project("P05", "A workflow engine in miniature",
            "A pipeline is a graph: each step makes output files from input files. Write the four functions at the heart of Make, Snakemake and Nextflow: "
            "an order in which the steps can run, the set of results that a change makes stale, a checksum of a file, and a cache key for a step.", "05_reproducible_workflows")

RNASEQ = {"trimmed": ["reads"], "index": ["transcripts"], "quant": ["trimmed", "index"], "summary": ["quant", "trimmed"]}
VARIANTS = {"aligned": ["reads", "genome_index"], "genome_index": ["genome"], "sorted": ["aligned"], "dedup": ["sorted"], "calls": ["dedup", "genome"], "stats": ["sorted"], "report": ["calls", "stats"]}


def _order_ok(fn):
    for rules in (RNASEQ, VARIANTS, {"a": []}, {"c": ["b"], "b": ["a"], "a": ["raw"]}):
        got = list(fn({k: list(v) for k, v in rules.items()}))
        if sorted(got) != sorted(rules): return 0.0, f"For {rules}: expected every output exactly once, got {got}."
        for i, out in enumerate(got):
            late = [d for d in rules[out] if d in rules and d not in got[:i]]
            if late: return 0.0, f"For {rules}: '{out}' is scheduled before its input '{late[0]}' exists. Your order: {got}."
    try: fn({"a": ["b"], "b": ["a"]})
    except ValueError: return 1.0, "Every step comes after its inputs, and a cycle is refused."
    except Exception as e: return 0.5, f"The orders are right. For a cycle (a needs b, b needs a) raise ValueError; you raised {type(e).__name__}."
    return 0.5, "The orders are right. But a cycle (a needs b, b needs a) has no valid order: raise ValueError."


@P.task(5, "`rules` maps each output to the list of things it needs. Names that are not keys are source files that already exist. Return the outputs in an order in which they can be made: every output after all the outputs it needs. "
           "Raise ValueError if the rules contain a cycle.",
        "Depth-first: to schedule an output, first schedule everything it needs, then append it. Keep a set of outputs 'in progress': meeting one of them again means a cycle.", _order_ok)
def run_order(rules):
    order, done, active = [], set(), set()
    def visit(name):
        if name in done or name not in rules: return
        if name in active: raise ValueError(f"cycle through {name}")
        active.add(name)
        for need in rules[name]: visit(need)
        active.discard(name); done.add(name); order.append(name)
    for name in rules: visit(name)
    return order


@P.task(4, "Return the set of outputs that must be made again when the things in `changed` (source files or outputs) have changed: every output that needs a changed thing, directly or through other outputs.",
        "Repeat until nothing is added: an output is stale if any of its inputs is changed or stale.",
        cases(lambda *a: stale(*a), [(RNASEQ, {"reads"}), (RNASEQ, {"transcripts"}), (RNASEQ, {"quant"}), (VARIANTS, {"genome"}), (VARIANTS, {"sorted"}), (VARIANTS, set()), (VARIANTS, {"unrelated"})], same=lambda x, y: set(x) == set(y), label=lambda a: f"{len(a[0])} rules, changed: {sorted(a[1])}"))
def stale(rules, changed):
    out = set(); grew = True
    while grew:
        grew = False
        for name, needs in rules.items():
            if name not in out and any(n in changed or n in out for n in needs): out.add(name); grew = True
    return out


def _files():
    d = Path(tempfile.mkdtemp()); out = []
    for name, content in (("empty", b""), ("text", b"ACGT\n" * 1000), ("binary", bytes(range(256)) * 5000)): (d / name).write_bytes(content); out.append((str(d / name),))
    return out


@P.task(3, "Return the SHA-256 checksum of a file as a hexadecimal string, reading the file in pieces so that a file larger than memory works.",
        "hashlib.sha256(), then update() with each block of, say, a megabyte, then hexdigest().", cases(lambda p: file_checksum(p), _files, same=lambda x, y: x == y, label=lambda a: Path(a[0]).name + " file"))
def file_checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def _key(fn):
    a = fn("quant", {"r1": "aa", "index": "bb"}, {"k": 25, "threads": 2}, "salmon 1.10")
    if not isinstance(a, str) or len(a) < 16: return 0.0, "Return a string of at least 16 characters."
    if a != fn("quant", {"index": "bb", "r1": "aa"}, {"threads": 2, "k": 25}, "salmon 1.10"): return 0.0, "The key changed when the same inputs and parameters were given in a different order."
    for what, args in (("the rule name", ("index", {"r1": "aa", "index": "bb"}, {"k": 25, "threads": 2}, "salmon 1.10")), ("an input's checksum", ("quant", {"r1": "ab", "index": "bb"}, {"k": 25, "threads": 2}, "salmon 1.10")),
                       ("a parameter", ("quant", {"r1": "aa", "index": "bb"}, {"k": 31, "threads": 2}, "salmon 1.10")), ("the tool version", ("quant", {"r1": "aa", "index": "bb"}, {"k": 25, "threads": 2}, "salmon 1.11")),
                       ("which input has which checksum", ("quant", {"r1": "bb", "index": "aa"}, {"k": 25, "threads": 2}, "salmon 1.10"))):
        if fn(*args) == a: return 0.0, f"The key stayed the same when {what} changed, so a stale result would be reused."
    return 1.0, "The key ignores order and changes with the rule, any input, any parameter and the tool version."


@P.task(4, "Return a cache key for one step: a string that is the same whenever the step would produce the same result, and different otherwise. It must depend on the rule's name, the checksums of its inputs "
           "(a dictionary name → checksum), its parameters (a dictionary) and the version of the tool, and must not depend on the order of the dictionaries.",
        "Serialise everything in a fixed order (json.dumps with sort_keys=True) and return the SHA-256 of that text.", _key)
def cache_key(rule, input_checksums, params, tool_version):
    return hashlib.sha256(json.dumps([rule, input_checksums, params, tool_version], sort_keys=True).encode()).hexdigest()
