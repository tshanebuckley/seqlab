"""P33: cell-cell communication from single-cell RNA: ligand-receptor scores, the label-shuffle test, and what that test does and does not show."""
import numpy as np
import pandas as pd

from .. import data
from . import p30
from .core import cases, project, threshold

P = project("P33", "Scoring who talks to whom",
            "Blood cells of two donors with cell types set by surface proteins, and a curated table of ligands and receptors. Average expression per cell type, handle receptors made of several subunits, "
            "score every ligand-receptor pair between every two cell types, and test the scores by shuffling the cell labels.", "33_cell_communication")

TAG_GENE = {"CD4": "CD4", "CD11b": "ITGAM", "CD25": "IL2RA", "CD27": "CD27", "CD28": "CD28", "CD56": "NCAM1", "CD62L": "SELL", "CD80": "CD80", "CD86": "CD86", "CD127": "IL7R", "CD137": "TNFRSF9",
            "CD197": "CCR7", "CD274": "CD274", "CD278": "ICOS", "PD-1": "PDCD1", "TIGIT": "TIGIT"}


def load_pairs():
    """The ligand-receptor pairs of CellPhoneDB v5: one row per interaction with `interaction` (name), `ligand` and `receptor` (each a tuple of gene symbols: one gene, or the subunits of a complex) and `classification`."""
    I = pd.read_csv(data.fetch("cpdb_interactions")); G = pd.read_csv(data.fetch("cpdb_genes")); X = pd.read_csv(data.fetch("cpdb_complexes"))
    symbol = G.drop_duplicates("uniprot").set_index("uniprot").hgnc_symbol.to_dict()
    complexes = {r.complex_name: tuple(symbol.get(u) for u in (r.uniprot_1, r.uniprot_2, r.uniprot_3, r.uniprot_4, r.uniprot_5) if isinstance(u, str)) for r in X.itertuples()}
    def genes(p): return complexes[p] if p in complexes else (symbol.get(p),)
    L = I[I.directionality == "Ligand-Receptor"]; out = pd.DataFrame(dict(interaction=L.interactors.to_numpy(), ligand=L.partner_a.map(genes).to_numpy(), receptor=L.partner_b.map(genes).to_numpy(), classification=L.classification.to_numpy()))
    whole = out.ligand.map(lambda g: all(isinstance(x, str) for x in g)) & out.receptor.map(lambda g: all(isinstance(x, str) for x in g))
    return out[whole].drop_duplicates("interaction").reset_index(drop=True)


def load_run(name="cite_pbmc10k", pairs=None):
    """One 10x run of blood cells with antibody tags. Cell types come from the surface proteins (the gates of notebook 30), not from RNA; cells that fit no gate are left out.
    Returns a dictionary: `E` (cells × genes, log(1 + counts per 10,000) for every gene of the ligand-receptor table that was measured), `genes`, `labels`, `types`,
    `protein` (cells × antibodies, centred log-ratio), `proteins`, and `tag_rna` (cells × genes raw counts for the genes that also have an antibody)."""
    import anndata as ad
    import scipy.sparse as sp
    pairs = load_pairs() if pairs is None else pairs; a = ad.read_h5ad(data.fetch(name)); X = sp.csr_matrix(a.X); names = pd.Index(a.var_names.astype(str))
    proteins = np.array([str(x).replace("_TotalSeqB", "") for x in a.uns["protein_names"]]); clr_values = p30.clr(np.asarray(a.obsm["protein_expression"]))
    labels = p30.gate(clr_values, proteins, np.zeros(a.n_obs, int)); keep = labels != "other"
    wanted = sorted({g for side in (pairs.ligand, pairs.receptor) for gs in side for g in gs} & set(names)); total = np.asarray(X.sum(1)).ravel()
    E = np.log1p(X[:, names.get_indexer(wanted)].toarray() / total[:, None] * 1e4)[keep]
    tagged = [g for t, g in TAG_GENE.items() if t in proteins and g in names]
    return dict(E=E, genes=np.array(wanted), labels=labels[keep], types=np.array(sorted(set(labels[keep]))), protein=clr_values[keep], proteins=proteins,
                tag_rna=pd.DataFrame(X[:, names.get_indexer(tagged)].toarray()[keep], columns=tagged))


def members(pairs, genes):
    """Translate the pairs into column indices of the expression matrix. Returns (kept pairs, ligand index lists, receptor index lists) for the pairs whose genes were all measured."""
    at = {g: i for i, g in enumerate(genes)}; ok = pairs.ligand.map(lambda g: all(x in at for x in g)) & pairs.receptor.map(lambda g: all(x in at for x in g)); kept = pairs[ok].reset_index(drop=True)
    return kept, [[at[x] for x in g] for g in kept.ligand], [[at[x] for x in g] for g in kept.receptor]


def expressed(E, labels, types, lig, rec, share=0.1):
    """pairs × senders × receivers, True where every ligand subunit is detected in at least `share` of the sender's cells and every receptor subunit in `share` of the receiver's."""
    F = np.stack([(E[labels == t] > 0).mean(0) for t in types]); return (partner_levels(F, lig).T[:, :, None] >= share) & (partner_levels(F, rec).T[:, None, :] >= share)


def _toy(seed, n=120, g=8, k=3):
    r = np.random.default_rng(seed); labels = np.array(list("abcdef"))[r.integers(0, k, n)]; E = r.gamma(0.6, 1, (n, g)) * (r.random((n, g)) < 0.6); E[labels == "a", 0] += 2; E[labels == "b", 1] += 2
    return E, labels, np.array(sorted(set(labels)))


@P.task(3, "`E` is cells × genes, `labels` gives the type of every cell and `types` the order wanted. Return the types × genes array of mean expression per cell type.",
        "One row per type: E[labels == t].mean(0). np.stack them.", cases(lambda *a: type_means(*a), lambda: [_toy(0), _toy(1, 300, 5, 4), (np.arange(12.0).reshape(4, 3), np.array(["x", "y", "x", "y"]), np.array(["y", "x"]))], label=lambda a: f"{a[0].shape[0]} cells, {len(a[2])} types"))
def type_means(E, labels, types):
    return np.stack([E[labels == t].mean(0) for t in types])


@P.task(3, "A receptor made of several subunits works only if all are present. `M` is types × genes and `groups` a list of lists of gene indices (one list per ligand or receptor; one index for a single gene). "
           "Return the types × partners array holding, for each partner, the **smallest** value among its subunits.",
        "M[:, group].min(1) for each group, stacked as columns.", cases(lambda M, g: partner_levels(M, g), lambda: [(type_means(*_toy(0)), [[0], [1, 2], [3, 4, 5]]), (np.array([[1.0, 5, 0], [2, 2, 2]]), [[0, 1], [2], [0, 1, 2]]), (type_means(*_toy(2)), [[7], [0, 7]])], label=lambda a: f"{len(a[1])} partners"))
def partner_levels(M, groups):
    return np.stack([M[:, g].min(1) for g in groups], axis=1)


@P.task(3, "`ligand` and `receptor` are types × pairs arrays (level of each pair's ligand and receptor in every cell type). Return the pairs × senders × receivers array of scores: the mean of the ligand's level in the sender and the receptor's level in the receiver.",
        "Broadcasting: (ligand.T[:, :, None] + receptor.T[:, None, :]) / 2.", cases(lambda a, b: scores(a, b), lambda: [(np.random.default_rng(0).random((3, 5)), np.random.default_rng(1).random((3, 5))), (np.array([[1.0], [3.0]]), np.array([[10.0], [20.0]])), (np.random.default_rng(2).random((6, 2)), np.random.default_rng(3).random((6, 2)))], label=lambda a: f"{a[0].shape[1]} pairs, {a[0].shape[0]} types"))
def scores(ligand, receptor):
    return (ligand.T[:, :, None] + receptor.T[:, None, :]) / 2


def _planted(seed):
    r = np.random.default_rng(seed); n, g = 400, 12; labels = np.array(["a", "b", "c", "d"])[r.integers(0, 4, n)]; E = r.gamma(0.5, 1, (n, g)) * (r.random((n, g)) < 0.5)
    for gene, t in ((0, "a"), (1, "b"), (2, "c"), (3, "c"), (4, "d")): E[labels == t, gene] += 1.5
    return E, labels, np.array(["a", "b", "c", "d"]), [[0], [2], [5], [6, 7], [8]], [[1], [3, 4], [9], [10], [11]]


def _agreement(fn):
    agree = []
    for seed in range(3):
        E, labels, types, lig, rec = _planted(seed); want = shuffle_test(E, labels, types, lig, rec, 999, np.random.default_rng(100 + seed))[1]; got = np.asarray(fn(E, labels, types, lig, rec, 299, np.random.default_rng(seed))[1])
        if got.shape != want.shape: return 0.0
        clear = (want < 0.02) | (want > 0.12); agree.append(((got < 0.05) == (want < 0.05))[clear].mean())
    return float(np.mean(agree))


@P.task(7, "The label-shuffle test. Compute the scores of all pairs with the true labels. Then, `n_perm` times, shuffle `labels` over the cells with `rng.permutation`, recompute, and count how often each shuffled score is at least the true one. "
           "Return (scores, p) with p = (1 + count) / (1 + n_perm), both pairs × senders × receivers. Graded on simulated cells with planted type-specific genes: your calls at p < 0.05 must agree with a long reference run wherever that run is clear.",
        "Write a helper that goes from labels to scores using your three functions above, call it once with the true labels and n_perm times with shuffled ones.",
        threshold(_agreement, 0.97, 0.9, text="{:.0%} of clear calls agree with the reference", better="higher"))
def shuffle_test(E, labels, types, lig, rec, n_perm=200, rng=None):
    rng = rng or np.random.default_rng(0)
    def run(lab): M = type_means(E, lab, types); return scores(partner_levels(M, lig), partner_levels(M, rec))
    S = run(labels); count = np.zeros(S.shape)
    for _ in range(n_perm): count += run(rng.permutation(labels)) >= S
    return S, (1 + count) / (1 + n_perm)


@P.task(2, "Two analyses each return a boolean array of calls over the same tests. Return their Jaccard index: the number called by both divided by the number called by at least one (0 if neither calls anything).",
        "(a & b).sum() / (a | b).sum(), guarding the empty case.", cases(lambda a, b: jaccard(a, b), lambda: [(np.random.default_rng(0).random((4, 3, 3)) < 0.4, np.random.default_rng(1).random((4, 3, 3)) < 0.4), (np.array([True, False]), np.array([True, False])), (np.zeros(5, bool), np.zeros(5, bool)), (np.array([True, True, False]), np.array([False, True, True]))], label=lambda a: f"{a[0].size} tests"))
def jaccard(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); either = (a | b).sum()
    return float((a & b).sum() / either) if either else 0.0
