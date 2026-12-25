"""P42: chemoinformatics: molecules as graphs, descriptors, fingerprints, similarity, and what a property model is worth on new chemistry."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, project

P = project("P42", "Molecules as data",
            "1,128 small molecules with measured water solubility. Count rule-of-five violations, compare fingerprints, fit a property model by least squares, find pairs of near-identical molecules that behave differently, "
            "and split the data so that the test set holds chemistry the model has not seen.", "42_chemoinformatics")

DESCRIPTORS = ["logp", "mw", "rotatable", "aromatic_share", "donors", "acceptors", "tpsa"]


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def load_esol():
    """The ESOL set (Delaney 2004): `name`, `smiles` and `logS`, the measured solubility in water as log10 of mol per litre."""
    d = pd.read_csv(data.fetch("esol_solubility")); return pd.DataFrame(dict(name=d["Compound ID"], smiles=d["smiles"].str.strip(), logS=d["measured log solubility in mols per litre"]))


def molecule(smiles):
    """An RDKit molecule from a SMILES string, or None if the string is not valid."""
    from rdkit import Chem
    _quiet(); return Chem.MolFromSmiles(str(smiles).strip())


def describe(smiles):
    """A table of descriptors computed from structure alone (one row per SMILES): `logp` (Crippen's estimate of the octanol-water partition coefficient), `mw`, `rotatable` bonds,
    `aromatic_share` (aromatic atoms / heavy atoms), hydrogen-bond `donors` and `acceptors`, and `tpsa` (polar surface area)."""
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    rows = []
    for s in smiles:
        m = molecule(s); rows.append(dict(logp=Crippen.MolLogP(m), mw=Descriptors.MolWt(m), rotatable=Lipinski.NumRotatableBonds(m), aromatic_share=sum(a.GetIsAromatic() for a in m.GetAtoms()) / m.GetNumHeavyAtoms(),
                                          donors=Lipinski.NumHDonors(m), acceptors=Lipinski.NumHAcceptors(m), tpsa=rdMolDescriptors.CalcTPSA(m)))
    return pd.DataFrame(rows)


def fingerprints(smiles, radius=2, size=2048):
    """Morgan (circular) fingerprints as a molecules × `size` array of 0 and 1."""
    from rdkit.Chem import AllChem
    generator = AllChem.GetMorganGenerator(radius=radius, fpSize=size)
    return np.array([np.frombuffer(generator.GetFingerprint(molecule(s)).ToBitString().encode(), "u1") - 48 for s in smiles], dtype=np.uint8)


def environments(smiles, radius=2, size=2048):
    """What is behind each bit of one molecule's fingerprint: a table with `bit`, `radius`, `centre` atom index and the `fragment` (the atoms within that many bonds of the centre, as SMILES)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = molecule(smiles); generator = AllChem.GetMorganGenerator(radius=radius, fpSize=size); extra = AllChem.AdditionalOutput(); extra.AllocateBitInfoMap(); generator.GetFingerprint(m, additionalOutput=extra); rows = []
    for bit, hits in sorted(extra.GetBitInfoMap().items()):
        centre, r = hits[0]
        if r == 0: fragment = m.GetAtomWithIdx(centre).GetSymbol() + (" (aromatic)" if m.GetAtomWithIdx(centre).GetIsAromatic() else "")
        else: bonds = Chem.FindAtomEnvironmentOfRadiusN(m, r, centre); fragment = Chem.MolToSmiles(Chem.PathToSubmol(m, bonds)) if len(bonds) else ""
        rows.append(dict(bit=bit, radius=r, centre=centre, times=len(hits), fragment=fragment))
    return pd.DataFrame(rows)


def scaffolds(smiles):
    """The Bemis-Murcko scaffold of each molecule (its ring systems and the chains linking them, as SMILES); the empty string for molecules without rings."""
    from rdkit.Chem.Scaffolds import MurckoScaffold
    return np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=molecule(s)) for s in smiles])


def drawing(smiles, width=260, height=200):
    """The molecule as an SVG string."""
    from rdkit.Chem.Draw import rdMolDraw2D
    d = rdMolDraw2D.MolDraw2DSVG(width, height); d.DrawMolecule(molecule(smiles)); d.FinishDrawing(); return d.GetDrawingText()


def _bits(seed, n=30, m=64, p=0.2): return (np.random.default_rng(seed).random((n, m)) < p).astype(np.uint8)


@P.task(2, "Lipinski's rule of five. Given arrays of molecular weight, logP, hydrogen-bond donors and acceptors, return for each molecule the number of violated rules: weight above 500, logP above 5, more than 5 donors, more than 10 acceptors.",
        "Four boolean arrays added together.", cases(lambda *a: rule_of_five(*a), lambda: [(np.array([180.0, 501, 900, 500]), np.array([1.2, 5.1, 7, 5]), np.array([1, 6, 9, 5]), np.array([3, 4, 15, 10])), (lambda r: (r.uniform(100, 800, 50), r.normal(3, 2, 50), r.integers(0, 9, 50), r.integers(0, 14, 50)))(np.random.default_rng(0))], label=lambda a: f"{len(a[0])} molecules"))
def rule_of_five(mw, logp, donors, acceptors):
    return (np.asarray(mw) > 500).astype(int) + (np.asarray(logp) > 5) + (np.asarray(donors) > 5) + (np.asarray(acceptors) > 10)


@P.task(3, "Tanimoto similarity between fingerprints. `A` (n × bits) and `B` (m × bits) hold 0 and 1. Return the n × m array of |a ∩ b| / |a ∪ b|: bits set in both, divided by bits set in either. Two empty fingerprints have similarity 0.",
        "both = A @ B.T (as floats); either = A.sum(1)[:, None] + B.sum(1)[None, :] − both. Guard division by zero.",
        cases(lambda A, B: tanimoto(A, B), lambda: [(_bits(0), _bits(1, 12)), (_bits(2, 5), _bits(2, 5)), (np.array([[1, 1, 0, 0], [0, 0, 0, 0]], np.uint8), np.array([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0]], np.uint8))], label=lambda a: f"{len(a[0])} × {len(a[1])} fingerprints"))
def tanimoto(A, B):
    A, B = np.asarray(A, np.float32), np.asarray(B, np.float32); both = A @ B.T; either = A.sum(1)[:, None] + B.sum(1)[None, :] - both
    return np.where(either > 0, both / np.where(either > 0, either, 1), 0.0)


def _regression(seed, n=80, k=3): r = np.random.default_rng(seed); X = r.normal(0, 1, (n, k)) * r.uniform(0.5, 50, k); return X, 1.5 + X @ r.normal(0, 1, k) / 10 + r.normal(0, 0.3, n)


@P.task(3, "Least squares with an intercept. Return the coefficient vector (intercept first, then one coefficient per column of `X`) that minimises the squared error of predicting `y`.",
        "Put a column of ones in front of X and call np.linalg.lstsq(…, rcond=None)[0].", cases(lambda X, y: least_squares(X, y), lambda: [_regression(0), _regression(1, 30, 1), (np.array([[0.0], [1], [2]]), np.array([1.0, 3, 5]))], label=lambda a: f"{a[0].shape[0]} molecules, {a[0].shape[1]} descriptors"))
def least_squares(X, y):
    X = np.asarray(X, float); return np.linalg.lstsq(np.c_[np.ones(len(X)), X], np.asarray(y, float), rcond=None)[0]


def _cliff_case(seed, n=40): r = np.random.default_rng(seed); F = _bits(seed, n, 32, 0.4); F[1] = F[0]; F[3] = F[2]; return tanimoto(F, F), r.normal(0, 1.5, n)


@P.task(3, "Activity cliffs. `S` is a symmetric molecules × molecules similarity matrix and `y` the measured property. Return the number of pairs (i < j) whose similarity is at least `min_similarity` and whose values differ by at least `min_difference`.",
        "np.triu_indices(len(y), 1) picks every pair once.", cases(lambda S, y, a, b: count_cliffs(S, y, a, b), lambda: [(*_cliff_case(0), 0.5, 1.0), (*_cliff_case(1), 0.99, 0.5), (*_cliff_case(2, 12), 0.0, 0.0)], label=lambda a: f"{len(a[1])} molecules, similarity ≥ {a[2]}, difference ≥ {a[3]}"))
def count_cliffs(S, y, min_similarity, min_difference):
    i, j = np.triu_indices(len(y), 1); y = np.asarray(y, float)
    return int(((np.asarray(S)[i, j] >= min_similarity) & (np.abs(y[i] - y[j]) >= min_difference)).sum())


def _scaffold_case(seed, n=60): r = np.random.default_rng(seed); return np.array(list("abcdefghij"))[np.minimum(r.geometric(0.3, n) - 1, 9)], 0.2


@P.task(4, "A scaffold split. `scaffold` gives a label for every molecule. Molecules with the same label must end up on the same side. Sort the groups by size, largest first (ties: the group whose first member has the lower index first). "
           "Go through them in that order and put a whole group into the training set if it still fits within (1 − test_share) × n molecules; otherwise into the test set. Return (train indices, test indices), each sorted.",
        "Build {label: [indices]}, sort with key=lambda g: (−len(g), g[0]), keep a running count of the training set.",
        cases(lambda s, t: scaffold_split(s, t), lambda: [_scaffold_case(0), _scaffold_case(1, 200), (np.array(["x", "y", "x", "z", "y", "x"]), 0.5), (np.array(["a", "b", "c", "d"]), 0.25)], label=lambda a: f"{len(a[0])} molecules, {len(set(a[0]))} scaffolds"))
def scaffold_split(scaffold, test_share=0.2):
    groups = {}
    for i, s in enumerate(scaffold): groups.setdefault(s, []).append(i)
    train, test = [], []; room = (1 - test_share) * len(scaffold)
    for g in sorted(groups.values(), key=lambda g: (-len(g), g[0])): (train if len(train) + len(g) <= room else test).extend(g)
    return np.array(sorted(train), dtype=int), np.array(sorted(test), dtype=int)
