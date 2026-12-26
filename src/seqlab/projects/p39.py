"""P39: protein structures: reading coordinates, contact maps, backbone dihedrals, superposition, and two measures of motion."""
import numpy as np
import pandas as pd

from .. import data
from .core import cases, close, project

P = project("P39", "Reading a protein structure",
            "Ubiquitin solved twice, by X-ray crystallography at 1.8 A and by NMR as fifteen models, and the HIV capsid C-terminal domain for contrast. "
            "Parse the coordinates, build a contact map, compute backbone dihedrals and assign secondary structure from them, superpose structures with the Kabsch algorithm, and compare crystal B-factors with the spread of the NMR models.",
            "39_protein_structures")

SOFT = dict(same=lambda a, b: close(a, b, 0.01))
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def pdb_text(name):
    """The raw text of one structure file: 'ubiquitin_xray', 'ubiquitin_nmr' or 'hiv_capsid_ctd'."""
    return data.fetch(name).read_text()


FRAME = dict(same=lambda a, b: close(a.to_dict("list"), b.to_dict("list"), 0.01))


def _snippet(name, lines):
    return "\n".join(pdb_text(name).splitlines()[:lines])


@P.task(4, "Read the atoms out of a PDB file. The format is fixed-width, not delimited, so the fields are cut by column position (1-based, inclusive): 13-16 the atom name, 17 the alternate-location letter, 18-20 the residue name, "
           "22 the chain, 23-26 the residue number, 31-38, 39-46 and 47-54 the three coordinates, 55-60 the occupancy, 61-66 the B-factor and 77-78 the element. Lines beginning ATOM or HETATM are atoms; a line beginning MODEL starts a new model, "
           "numbered in columns 11-14. Return a DataFrame with the columns model, record, name, altloc, resname, chain, resseq, x, y, z, occupancy, bfactor, element, with the numbers as numbers and the text stripped of spaces.",
        "line[12:16].strip() is the atom name: Python slices are 0-based and exclude the end, so column 13 to 16 is [12:16].",
        cases(lambda t: parse_pdb(t), lambda: [(_snippet("ubiquitin_xray", 400),), (_snippet("hiv_capsid_ctd", 300),), (_snippet("ubiquitin_nmr", 200),)],
              label=lambda a: f"{len(a[0].splitlines())} lines of a PDB file", **FRAME))
def parse_pdb(text):
    """Every atom in a PDB file, as a table. The format is fixed-width, not delimited: columns 13-16 hold the atom name, 17 the alternate-location letter,
    18-20 the residue name, 22 the chain, 23-26 the residue number, 31-54 the three coordinates, 55-60 occupancy and 61-66 the B-factor (1-based, inclusive).
    Returns a DataFrame with model, record, name, altloc, resname, chain, resseq, x, y, z, occupancy, bfactor, element."""
    rows = []; model = 1
    for line in text.splitlines():
        if line.startswith("MODEL"): model = int(line[10:14])
        elif line.startswith(("ATOM  ", "HETATM")):
            rows.append((model, line[:6].strip(), line[12:16].strip(), line[16].strip(), line[17:20].strip(), line[21].strip(), int(line[22:26]),
                         float(line[30:38]), float(line[38:46]), float(line[46:54]), float(line[54:60] or 1), float(line[60:66] or 0), line[76:78].strip()))
    return pd.DataFrame(rows, columns=["model", "record", "name", "altloc", "resname", "chain", "resseq", "x", "y", "z", "occupancy", "bfactor", "element"])


def protein_atoms(atoms, model=1, chain=None):
    """The protein atoms of one model: drops waters and other heteroatoms, and keeps the first alternate location of any atom with more than one."""
    d = atoms[(atoms.model == model) & (atoms.record == "ATOM") & (atoms.resname.isin(AA3))]
    if chain is not None: d = d[d.chain == chain]
    return d[d.altloc.isin(["", "A"])].reset_index(drop=True)


def ca_coords(atoms, model=1, chain=None):
    """The alpha-carbon coordinates of one model, as (n, 3), with the residue numbers."""
    d = protein_atoms(atoms, model, chain); d = d[d.name == "CA"].drop_duplicates("resseq")
    return d[["x", "y", "z"]].to_numpy(float), d.resseq.to_numpy()


def sequence(atoms, model=1, chain=None):
    """The one-letter sequence of the residues that have coordinates."""
    d = protein_atoms(atoms, model, chain)[["resseq", "resname"]].drop_duplicates("resseq")
    return "".join(AA3[r] for r in d.resname)


def helix_sheet(text):
    """Where the depositors said the helices and strands are. Returns {resseq: 'H' or 'E'} from the file's own HELIX and SHEET records."""
    out = {}
    for line in text.splitlines():
        if line.startswith("HELIX "): out |= {i: "H" for i in range(int(line[21:25]), int(line[33:37]) + 1)}
        elif line.startswith("SHEET "): out |= {i: "E" for i in range(int(line[22:26]), int(line[33:37]) + 1)}
    return out


def nmr_models(atoms, name="CA"):
    """One array of (models, residues, 3) for the named backbone atom across every model of an NMR file, and the residue numbers."""
    d = atoms[(atoms.record == "ATOM") & (atoms.name == name) & atoms.resname.isin(AA3)]
    res = np.sort(d[d.model == d.model.min()].resseq.unique())
    out = [d[(d.model == m) & d.resseq.isin(res)].sort_values("resseq")[["x", "y", "z"]].to_numpy(float) for m in sorted(d.model.unique())]
    return np.array(out), res


# ------------------------------------------------------------------ geometry
@P.task(3, "The contact map. Given alpha-carbon coordinates as an (n, 3) array, return a boolean (n, n) matrix that is True where two residues are closer than `cutoff` angstroms, with the diagonal set to False. "
           "This is the picture of a fold: a helix shows a band beside the diagonal, an antiparallel sheet a stripe at right angles to it.",
        "Broadcasting: coords[:, None, :] - coords[None, :, :] gives every difference at once.",
        cases(lambda c, k: contact_map(c, k), lambda: [(ca_coords(parse_pdb(pdb_text("ubiquitin_xray")))[0], 8.0), (ca_coords(parse_pdb(pdb_text("hiv_capsid_ctd")))[0], 10.0),
                                                       (np.array([[0.0, 0, 0], [3, 0, 0], [9, 0, 0]]), 5.0)], label=lambda a: f"{len(a[0])} residues at {a[1]:g} A"))
def contact_map(coords, cutoff=8.0):
    """Which residues are within `cutoff` angstroms of each other. Returns a boolean (n, n) matrix with its diagonal set to False."""
    c = np.asarray(coords, float); d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    m = d < cutoff; np.fill_diagonal(m, False); return m


def _tors():
    r = np.random.default_rng(0); return [tuple(r.normal(size=(4, 3))) for _ in range(3)]


@P.task(4, "The torsion angle about the p1-p2 bond, in degrees, between -180 and 180. Take b0 = p0 - p1, b1 = p2 - p1 and b2 = p3 - p2. Normalise b1, project b0 and b2 onto the plane perpendicular to it, "
           "and take the signed angle between those projections: atan2 of (b1 x v) . w and v . w. The backbone dihedrals phi and psi are this function applied to four consecutive backbone atoms.",
        "v = b0 - (b0 . b1) b1 removes the component along the bond.",
        cases(lambda a, b, c, d: dihedral(a, b, c, d), lambda: [t for t in _tors()] + [(np.array([1.0, 0, 0]), np.zeros(3), np.array([0.0, 1, 0]), np.array([0.0, 1, 1]))],
              label=lambda a: "four points", **SOFT))
def dihedral(p0, p1, p2, p3):
    """The torsion angle about the p1-p2 bond, in degrees, in the range (-180, 180].
    Build b0 = p0 - p1, b1 = p2 - p1 and b2 = p3 - p2, project b0 and b2 onto the plane perpendicular to b1, and take the signed angle between the projections."""
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2; b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1; w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def phi_psi(atoms, model=1, chain=None):
    """Backbone dihedrals for every residue with the neighbours it needs. Returns a DataFrame with resseq, resname, phi, psi (NaN at the ends)."""
    d = protein_atoms(atoms, model, chain); d = d[d.name.isin(["N", "CA", "C"])].drop_duplicates(["resseq", "name"])
    pos = {(r.resseq, r.name): np.array([r.x, r.y, r.z]) for r in d.itertuples()}
    res = sorted({r for r, _ in pos}); rows = []
    for i, r in enumerate(res):
        prev_c = pos.get((res[i - 1], "C")) if i and res[i - 1] == r - 1 else None
        next_n = pos.get((res[i + 1], "N")) if i + 1 < len(res) and res[i + 1] == r + 1 else None
        n, ca, c = pos.get((r, "N")), pos.get((r, "CA")), pos.get((r, "C"))
        have = n is not None and ca is not None and c is not None
        phi = dihedral(prev_c, n, ca, c) if have and prev_c is not None else np.nan
        psi = dihedral(n, ca, c, next_n) if have and next_n is not None else np.nan
        rows.append((r, d[d.resseq == r].resname.iloc[0], phi, psi))
    return pd.DataFrame(rows, columns=["resseq", "resname", "phi", "psi"])


def assign_secondary(phi, psi):
    """A crude secondary-structure call from the backbone dihedrals alone: 'H' in the right-handed helix region (phi -100 to -30, psi -80 to -5),
    'E' in the extended region (phi -180 to -45, psi 90 to 180 or psi -180 to -170), otherwise '-'. Hydrogen bonds, which real assignment uses, are not looked at."""
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    helix = (phi > -100) & (phi < -30) & (psi > -80) & (psi < -5)
    sheet = (phi > -180) & (phi < -45) & (((psi > 90) & (psi <= 180)) | ((psi >= -180) & (psi < -170)))
    return np.where(helix, "H", np.where(sheet, "E", "-"))


# ------------------------------------------------------------------ superposition
def _pairs():
    x = ca_coords(parse_pdb(pdb_text("ubiquitin_xray")))[0]; m = nmr_models(parse_pdb(pdb_text("ubiquitin_nmr")))[0]
    return [(m[0], x), (m[3], m[7]), (x[:20], m[0][:20])]


@P.task(4, "Superposition by the Kabsch algorithm. Return (rotation, rmsd): the 3x3 rotation that best fits `mobile` onto `target`, and the root mean square distance after it. "
           "Centre both sets on their own mean, form C = mobile_centred^T target_centred, take its singular value decomposition C = U S V^T, and the rotation is V D U^T, "
           "where D is the identity with its last entry replaced by the sign of det(V U^T), which stops the fit from reflecting the molecule.",
        "np.linalg.svd returns u, s, vt with vt already transposed.",
        cases(lambda a, b: kabsch(a, b), _pairs, label=lambda a: f"{len(a[0])} points", **SOFT))
def kabsch(mobile, target):
    """The rotation that best fits `mobile` onto `target` after centring both. Returns (rotation, rmsd).
    Centre both sets, form the covariance matrix C = mobile_centred^T target_centred, take its SVD, and correct the sign so the rotation is proper."""
    a, b = np.asarray(mobile, float), np.asarray(target, float)
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(ac.T @ bc)
    sign = np.sign(np.linalg.det(vt.T @ u.T)); d = np.diag([1.0, 1.0, sign])
    r = vt.T @ d @ u.T
    fitted = ac @ r.T
    return r, float(np.sqrt(((fitted - bc) ** 2).sum() / len(a)))


def superpose(mobile, target):
    """`mobile` moved onto `target`: centred, rotated by the Kabsch rotation, and shifted to the target's centre."""
    a, b = np.asarray(mobile, float), np.asarray(target, float); r, _ = kabsch(a, b)
    return (a - a.mean(0)) @ r.T + b.mean(0)


@P.task(3, "Per-residue fluctuation across an ensemble, given as (models, residues, 3). Superpose every model onto the first with `superpose`, then for each residue take the root mean square distance from its own mean position across the models. "
           "Returns one number per residue, in angstroms.",
        "After superposing, d = fitted - fitted.mean(0); the answer is sqrt((d ** 2).sum(-1).mean(0)).",
        cases(lambda m: rmsf(m), lambda: [(nmr_models(parse_pdb(pdb_text("ubiquitin_nmr")))[0],), (nmr_models(parse_pdb(pdb_text("ubiquitin_nmr")))[0][:4, :30],)],
              label=lambda a: f"{a[0].shape[0]} models of {a[0].shape[1]} residues", **SOFT))
def rmsf(models):
    """Per-residue fluctuation across an ensemble of (models, residues, 3): superpose every model onto the first, then take the root mean square distance of each residue from its own mean position."""
    m = np.asarray(models, float); fitted = np.array([superpose(x, m[0]) for x in m])
    return np.sqrt(((fitted - fitted.mean(0)) ** 2).sum(-1).mean(0))


@P.task(2, "From a crystallographic B-factor to a displacement. An isotropic B-factor is defined as B = 8 pi^2 <u^2> / 3, where <u^2> is the mean square displacement of the atom in three dimensions. "
           "Return the implied root mean square displacement in angstroms. A B-factor of 20 corresponds to about 0.87 A.",
        "One line.",
        cases(lambda b: bfactor_rmsf(b), lambda: [(np.array([5.0, 20.0, 60.0]),), (np.linspace(0, 100, 11),)], label=lambda a: f"{len(a[0])} B-factors", **SOFT))
def bfactor_rmsf(bfactor):
    """The fluctuation a crystallographic B-factor implies, in angstroms: B = 8 pi^2 <u^2> / 3 for an isotropic atom, so rmsf = sqrt(3 B / (8 pi^2))."""
    return np.sqrt(3.0 * np.asarray(bfactor, float) / (8.0 * np.pi ** 2))
