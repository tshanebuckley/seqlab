import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="50 Protein structures")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import stats

    from seqlab import data, io, ui
    from seqlab.ui import C

    ui.set_style()
    return C, mo, np, pd, plt, stats, ui


@app.cell(hide_code=True)
def _(ui):
    ui.header("39 · Protein structures: coordinates, contacts, and two kinds of motion", 55, [
        "read a coordinate file yourself, columns and all, and see what it leaves out",
        "turn coordinates into a contact map and recognise a fold in it",
        "compute backbone dihedrals, plot a Ramachandran diagram, and see how far they get you towards secondary structure",
        "derive and use the Kabsch superposition, and read an RMSD honestly",
        "compare crystal B-factors with the spread of an NMR ensemble, two experiments that disagree about what moves",
    ], ["ubiquitin_xray", "ubiquitin_nmr", "hiv_capsid_ctd"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Everything in the earlier protein notebooks worked from sequence: peptides matched to spectra, proteins inferred from peptides. A structure is a different kind of evidence. It is a list of atom positions, produced by fitting a model to diffraction or to NMR restraints, and it carries its own uncertainties, which the file records only partly.

    Ubiquitin is a good test case because it has been solved twice by different methods:

    - **1UBI**, X-ray crystallography at 1.8 Å, with a B-factor on every atom.
    - **2K39**, an NMR ensemble: fifteen models of the same 76 residues, refined against residual dipolar couplings to represent motion in solution rather than one best structure.

    For contrast there is **1A8O**, the C-terminal domain of the HIV-1 capsid protein, an all-helical fold.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What is actually in the file

    The PDB format is fixed-width. Fields are cut by column position, not by whitespace, because atom names like `CA` and `C A` must stay distinguishable and a coordinate can run into its neighbour. Splitting on spaces works until it does not.

    Each atom line also carries three things worth looking at: an **alternate location** letter, where the refinement modelled two conformations; an **occupancy**, the fraction of unit cells in which the atom sits there; and a **B-factor**, which this notebook returns to.
    """)


@app.cell
def _():
    from seqlab.projects import p39

    xray_text = p39.pdb_text("ubiquitin_xray"); xray = p39.parse_pdb(xray_text)
    caps_text = p39.pdb_text("hiv_capsid_ctd"); caps = p39.parse_pdb(caps_text)
    nmr = p39.parse_pdb(p39.pdb_text("ubiquitin_nmr"))
    xray_ca, xray_res = p39.ca_coords(xray); caps_ca, caps_res = p39.ca_coords(caps)
    nmr_models, nmr_res = p39.nmr_models(nmr)
    return (
        caps,
        caps_ca,
        caps_res,
        caps_text,
        nmr,
        nmr_models,
        nmr_res,
        p39,
        xray,
        xray_ca,
        xray_res,
        xray_text,
    )


@app.cell(hide_code=True)
def _(caps, caps_res, mo, nmr, nmr_res, pd, xray, xray_res, xray_text):
    _seqres = sum(int(l[13:17]) for l in xray_text.splitlines() if l.startswith("SEQRES   1"))
    _alt = xray[xray.altloc != ""]
    mo.vstack([mo.ui.table(pd.DataFrame([
        dict(file="1UBI (X-ray)", atoms=len(xray), protein=int((xray.record == "ATOM").sum()), waters=int((xray.resname == "HOH").sum()), residues=len(xray_res), models=int(xray.model.nunique())),
        dict(file="2K39 (NMR)", atoms=len(nmr), protein=int((nmr.record == "ATOM").sum()), waters=int((nmr.resname == "HOH").sum()), residues=len(nmr_res), models=int(nmr.model.nunique())),
        dict(file="1A8O (X-ray)", atoms=len(caps), protein=int((caps.record == "ATOM").sum()), waters=int((caps.resname == "HOH").sum()), residues=len(caps_res), models=int(caps.model.nunique())),
    ]), selection=None),
        mo.md(f"**The sequence in the file is not the sequence you see.** 1UBI declares {_seqres} residues in its SEQRES records and {len(xray_res)} have coordinates, so here nothing is missing. "
              f"That is unusual: a disordered loop or tail is simply absent from most structures, with no gap marker, so a naive reader joins residue 40 to residue 55 and measures a distance that no experiment supports.\n\n"
              f"1UBI models no alternate locations at all, but {int((xray.occupancy < 1).sum())} of its atoms carry an occupancy below 1, which says the refinement could only place them in some unit cells. "
              f"Averaging over copies is what a crystal structure does; a side chain with occupancy 0.5 is not half there in any one molecule. "
              f"The hydrogens are missing from both crystal structures, as X-ray at this resolution cannot see them; the NMR file has {int((nmr[nmr.model == 1].element == 'H').sum())} of them in each model, because NMR is about hydrogens.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The fold as a picture: contact maps

    Strip everything but the alpha carbons and ask which residues are near each other. The resulting matrix shows the fold directly: a helix puts residue *i* near *i*+3 and *i*+4, so it draws a thick band along the diagonal; an antiparallel strand pair runs the other way, so it draws a stripe perpendicular to the diagonal; a parallel pair draws one parallel to it.
    """)


@app.cell
def _(mo):
    cutoff_ui = mo.ui.slider(5.0, 14.0, step=0.5, value=8.0, label="Contact when the alpha carbons are closer than (Å)", show_value=True)
    cutoff_ui
    return (cutoff_ui,)


@app.cell(hide_code=True)
def _(caps_ca, caps_res, cutoff_ui, mo, np, p39, plt, xray_ca, xray_res):
    _u = p39.contact_map(xray_ca, cutoff_ui.value); _c = p39.contact_map(caps_ca, cutoff_ui.value)
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for _a, _m, _r, _t in ((_ax[0], _u, xray_res, "Ubiquitin (1UBI): a beta-grasp fold"), (_ax[1], _c, caps_res, "HIV capsid C-terminal domain (1A8O): all helix")):
        _a.imshow(_m, cmap="Greys", origin="lower", extent=[_r[0], _r[-1], _r[0], _r[-1]])
        _a.set(xlabel="Residue", ylabel="Residue", title=_t)
    mo.vstack([_fig, mo.md(f"At {cutoff_ui.value:g} Å, ubiquitin averages **{_u.sum(1).mean():.1f}** contacts per residue and the capsid domain **{_c.sum(1).mean():.1f}**. "
        f"The off-diagonal stripes in the left panel are the beta sheet: the long one running from the top left to the bottom right is the antiparallel pair of the first two strands. The right panel has almost nothing off the diagonal, which is what an all-helical domain looks like. "
        f"Raising the cutoff fills the map in: by {14:g} Å, {np.mean(p39.contact_map(xray_ca, 14).sum(1)):.0f} residues count as contacts and the fold is no longer legible. 8 Å between alpha carbons is the usual compromise.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Backbone dihedrals

    The backbone has two free rotations per residue: **phi** about the N-Cα bond and **psi** about the Cα-C bond. Each is a torsion angle about a bond, computed from four atoms.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The torsion angle from four points", [
        (r"b_0 = p_0 - p_1,\quad b_1 = p_2 - p_1,\quad b_2 = p_3 - p_2", "Three bond vectors. The torsion is the rotation about b₁, the central bond."),
        (r"\hat{b}_1 = b_1 / \lVert b_1 \rVert", "Normalise the axis, because only the direction matters."),
        (r"v = b_0 - (b_0 \cdot \hat{b}_1)\,\hat{b}_1, \qquad w = b_2 - (b_2 \cdot \hat{b}_1)\,\hat{b}_1", "Project the outer bonds onto the plane perpendicular to the axis. What is left is what rotates."),
        (r"\cos\theta = \frac{v \cdot w}{\lVert v\rVert\,\lVert w\rVert}", "The angle between the projections. But a cosine cannot tell +60° from −60°."),
        (r"\theta = \operatorname{atan2}\big((\hat{b}_1 \times v)\cdot w,\; v \cdot w\big)", "Taking the sine from the cross product and using atan2 gives the signed angle over the whole circle. Sign matters: −60° is a helix, +60° is not."),
    ], height=350)


@app.cell
def _(caps, caps_text, np, p39, xray, xray_text):
    xray_dihedral = p39.phi_psi(xray); caps_dihedral = p39.phi_psi(caps)
    xray_called = p39.assign_secondary(xray_dihedral.phi, xray_dihedral.psi); caps_called = p39.assign_secondary(caps_dihedral.phi, caps_dihedral.psi)
    xray_said = np.array([p39.helix_sheet(xray_text).get(r, "-") for r in xray_dihedral.resseq]); caps_said = np.array([p39.helix_sheet(caps_text).get(r, "-") for r in caps_dihedral.resseq])
    return (
        caps_called,
        caps_dihedral,
        caps_said,
        xray_called,
        xray_dihedral,
        xray_said,
    )


@app.cell(hide_code=True)
def _(
    C,
    caps_called,
    caps_dihedral,
    caps_said,
    mo,
    plt,
    xray_called,
    xray_dihedral,
    xray_said,
):
    _fig, _ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for _a, _d, _said, _t in ((_ax[0], xray_dihedral, xray_said, "Ubiquitin"), (_ax[1], caps_dihedral, caps_said, "HIV capsid CTD")):
        for _lab, _col, _name in (("H", C["orange"], "depositors say helix"), ("E", C["blue"], "depositors say strand"), ("-", C["grey"], "neither")):
            _m = _said == _lab; _a.plot(_d.phi[_m], _d.psi[_m], "o", color=_col, ms=5, alpha=0.8, label=_name)
        _a.add_patch(plt.Rectangle((-100, -80), 70, 75, fill=False, color=C["orange"], ls="--")); _a.add_patch(plt.Rectangle((-180, 90), 135, 90, fill=False, color=C["blue"], ls="--"))
        _a.set(xlim=(-180, 180), ylim=(-180, 180), xlabel="phi (°)", ylabel="psi (°)", title=f"{_t}: Ramachandran", xticks=[-180, -90, 0, 90, 180], yticks=[-180, -90, 0, 90, 180])
        _a.axhline(0, color="k", lw=0.4); _a.axvline(0, color="k", lw=0.4)
    _ax[0].legend(fontsize=7, loc="upper right")
    _agree = (xray_called == xray_said); _cagree = (caps_called == caps_said)
    mo.vstack([_fig, mo.md(f"The points fall where they should: a tight cluster in the helical region at the lower left, a broad cluster in the extended region at the upper left, and a few glycines in the mirror-image region on the right. "
        f"The dashed boxes are the rules used here to call helix and strand from the angles alone.\n\n"
        f"**Those rules agree with the depositors' own annotation on {_agree.mean():.0%} of ubiquitin's residues and {_cagree.mean():.0%} of the capsid domain's.** "
        f"The disagreements are nearly all one way: {int(((xray_said == '-') & (xray_called == 'E')).sum())} ubiquitin residues sit in the extended box without being part of a sheet. "
        f"Being extended is a property of one residue; being in a sheet means hydrogen bonding to another strand, which dihedrals cannot see. Real assignment (DSSP) finds the hydrogen bonds first. The lesson is not that the rule is bad but that secondary structure is a claim about pairs, not angles.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Superposition: how different are two structures?

    To compare two structures you must first remove the arbitrary part: where the molecule sits and how it is turned. That is the **Kabsch** problem, and it has a closed-form answer.
    """)


@app.cell(hide_code=True)
def _(ui):
    ui.derivation("The rotation that fits one structure onto another", [
        (r"\min_{R}\ \sum_i \lVert R a_i - b_i \rVert^2 \quad\text{with}\quad R^\top R = I", "Both sets are first centred on their own mean, which deals with translation. What is left is a rotation."),
        (r"\sum_i \lVert R a_i - b_i\rVert^2 = \sum_i \lVert a_i\rVert^2 + \lVert b_i \rVert^2 - 2\operatorname{tr}(R\,A^\top B)", "Expanding, the only term that depends on R is a trace. Minimising the distance means maximising that trace."),
        (r"C = A^\top B = U S V^\top", "Take the singular value decomposition of the covariance matrix between the two centred sets."),
        (r"\operatorname{tr}(R\,C) = \operatorname{tr}(S\, V^\top R\, U) \le \operatorname{tr}(S)", "The trace is largest when V^T R U is the identity, because the singular values are non-negative and an orthogonal matrix cannot push a diagonal entry past 1."),
        (r"R = V D U^\top, \qquad D = \operatorname{diag}(1, 1, \operatorname{sign}\det(VU^\top))", "So the rotation is read straight off the decomposition. The sign correction matters: without it the best fit can be a reflection, which superposes a molecule on its mirror image."),
    ], height=360)


@app.cell
def _(nmr_models, ui):
    model_slider, model_view = ui.play("NMR model", stop=len(nmr_models) - 1, value=0)
    model_view
    return (model_slider,)


@app.cell
def _(model_slider, nmr_models, np, p39, xray_ca):
    chosen = int(model_slider.value["value"])
    fit_rmsd = np.array([p39.kabsch(m, xray_ca)[1] for m in nmr_models])
    pair_rmsd = np.array([p39.kabsch(nmr_models[i], nmr_models[j])[1] for i in range(len(nmr_models)) for j in range(i)])
    fitted = p39.superpose(nmr_models[chosen], xray_ca)
    return chosen, fit_rmsd, fitted, pair_rmsd


@app.cell(hide_code=True)
def _(C, chosen, fit_rmsd, fitted, mo, nmr_res, np, pair_rmsd, plt, xray_ca):
    _fig = plt.figure(figsize=(10.5, 4.2)); _a0 = _fig.add_subplot(1, 2, 1, projection="3d"); _a1 = _fig.add_subplot(1, 2, 2)
    _a0.plot(*xray_ca.T, color=C["blue"], lw=2, label="1UBI (crystal)"); _a0.plot(*fitted.T, color=C["orange"], lw=2, label=f"2K39 model {chosen + 1}")
    _a0.set(xticklabels=[], yticklabels=[], zticklabels=[], title="Backbone traces, superposed"); _a0.legend(fontsize=8)
    _a1.plot(nmr_res, np.linalg.norm(fitted - xray_ca, axis=1), color=C["orange"], lw=1.5)
    _a1.set(xlabel="Residue", ylabel="Distance after fitting (Å)", title=f"Where model {chosen + 1} differs from the crystal", yscale="log")
    _a1.axhline(1.0, color=C["grey"], ls=":", lw=0.9)
    mo.vstack([_fig, mo.md(f"Model {chosen + 1} sits **{fit_rmsd[chosen]:.2f} Å** from the crystal structure over all 76 alpha carbons, and the fifteen models range from **{fit_rmsd.min():.2f} to {fit_rmsd.max():.2f} Å**. "
        f"Models differ from each other by {pair_rmsd.mean():.2f} Å on average, which is the same order: the ensemble is not clustered around the crystal structure, it is spread around it.\n\n"
        f"An RMSD is a single number over whatever atoms you chose, and it hides where the difference is. Fitting all 76 residues spreads the error of a mobile tail over the whole molecule; "
        f"fitting the {int((np.linalg.norm(fitted - xray_ca, axis=1) < 1).sum())} residues that are already within 1 Å would give a much smaller number and a much less honest one. Always say which atoms an RMSD was computed over.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Two experiments, two accounts of what moves

    Both files claim to say something about flexibility, in different units.

    A crystallographic **B-factor** is defined by $B = 8\pi^2 \langle u^2 \rangle / 3$, where $\langle u^2\rangle$ is the mean square displacement of the atom in three dimensions. So it converts to a root mean square displacement in ångströms. It mixes real motion with static disorder across the crystal, with refinement choices, and with whatever the model could not explain.

    An **NMR ensemble** gives the spread of the models themselves, which is a statement about which restraints were satisfied by many conformations, not a measured amplitude. 2K39 was refined to represent motion deliberately, so its spread is wider than a typical ensemble's.
    """)


@app.cell
def _(nmr_models, p39, stats, xray):
    nmr_rmsf = p39.rmsf(nmr_models)
    xray_bca = p39.protein_atoms(xray).query("name == 'CA'").drop_duplicates("resseq").bfactor.to_numpy()
    xray_rmsf = p39.bfactor_rmsf(xray_bca)
    rmsf_rho = float(stats.spearmanr(nmr_rmsf, xray_rmsf).statistic)
    return nmr_rmsf, rmsf_rho, xray_rmsf


@app.cell(hide_code=True)
def _(C, mo, nmr_res, nmr_rmsf, np, plt, rmsf_rho, xray_res, xray_rmsf):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax[0].plot(nmr_res, nmr_rmsf, color=C["orange"], lw=1.8, label="NMR ensemble spread")
    _ax[0].plot(xray_res, xray_rmsf, color=C["blue"], lw=1.8, label="from crystal B-factors")
    _ax[0].set(xlabel="Residue", ylabel="Root mean square displacement (Å)", title="How much does each residue move?", yscale="log"); _ax[0].legend(fontsize=8)
    _ax[1].plot(xray_rmsf, nmr_rmsf, "o", color=C["grey"], ms=5, alpha=0.8)
    for _i in np.argsort(-nmr_rmsf)[:5]: _ax[1].annotate(f"{nmr_res[_i]}", (xray_rmsf[_i], nmr_rmsf[_i]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    _ax[1].set(xlabel="From crystal B-factors (Å)", ylabel="NMR ensemble spread (Å)", title=f"Spearman {rmsf_rho:.2f}", yscale="log")
    mo.vstack([_fig, mo.md(f"The crystal says ubiquitin moves between {xray_rmsf.min():.2f} and {xray_rmsf.max():.2f} Å, averaging {xray_rmsf.mean():.2f}. The NMR ensemble says {nmr_rmsf.min():.2f} to {nmr_rmsf.max():.2f} Å, averaging {nmr_rmsf.mean():.2f}: "
        f"**{nmr_rmsf.mean() / xray_rmsf.mean():.1f} times wider**, and the rank correlation between them is only **{rmsf_rho:.2f}**.\n\n"
        f"They agree about the C-terminal tail: residues {', '.join(str(r) for r in sorted(nmr_res[np.argsort(-nmr_rmsf)[:4]]))} are the most mobile by both accounts, which is the tail that gets conjugated to other proteins. "
        f"They disagree about residues {', '.join(str(r) for r in sorted(nmr_res[np.argsort(-nmr_rmsf)[4:6]]))}, in the loop after the first beta hairpin, which the ensemble makes mobile and the crystal does not. "
        f"That loop is next to the hydrophobic patch ubiquitin binds its partners with, and its motion in solution is exactly what the RDC refinement was designed to capture. In the crystal it is held by packing against a neighbouring molecule.\n\n"
        f"Neither number is wrong. They answer different questions, and neither is an error bar on an atom position.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What a structure does not tell you

    A coordinate file is a model fitted to data, and the data are not in the file. A few habits follow:

    - **Check what is missing.** Compare SEQRES with the residues that have coordinates before measuring any distance across a gap.
    - **Resolution is not accuracy.** At 1.8 Å a backbone position is good to roughly 0.1-0.2 Å and a surface side chain to much worse. One number does not apply to every atom; that is what B-factors are for, imperfectly.
    - **One crystal is one environment.** Crystal packing holds loops still and occasionally changes them.
    - **An ensemble is not a probability distribution.** The number of models is a choice, and the spread reflects the restraints used.
    - **Predicted models have their own version of this.** AlphaFold's pLDDT is a predicted confidence, not a measurement, and a low-confidence region may be genuinely disordered or merely hard. Fetching a model and comparing it with both experiments here is the natural next exercise; it needs a network call to AlphaFold DB, which this notebook deliberately does not make for you.
    """)


@app.cell(hide_code=True)
def _(mo, ui):
    mo.vstack([
        ui.quiz("A paper reports that two structures of the same protein are 'essentially identical, RMSD 0.4 Å'. What should you ask first?",
                ["Which atoms the RMSD was computed over, since fitting a subset or dropping mobile regions changes it entirely",
                 "Whether the structures were solved by the same laboratory",
                 "Whether 0.4 Å is below the resolution",
                 "Nothing; 0.4 Å is small by any standard"],
                0, "An RMSD over the ordered core and an RMSD over all atoms can differ several-fold for the same pair. The number is meaningless without the atom selection, and a selection chosen after seeing the fit is worse than meaningless."),
        ui.quiz("A residue in a crystal structure has a high B-factor. Which conclusion is justified?",
                ["The residue moves rapidly in solution",
                 "Its position is poorly determined by this experiment, for reasons that include motion, static disorder across the crystal, and the refinement",
                 "The residue is in a disordered loop",
                 "The structure is of low quality"],
                1, "B-factors are fitted parameters that absorb everything the model cannot place precisely. In this notebook the crystal and the NMR ensemble rank the residues differently, which is what happens when two methods measure different things."),
        ui.quiz("Why can a residue's phi and psi angles not decide whether it is in a beta sheet?",
                ["Because the angles are measured with too much error",
                 "Because a sheet is defined by hydrogen bonds between strands, which involve a partner residue the angles know nothing about",
                 "Because phi and psi are undefined for the first and last residues",
                 "Because glycine can adopt any angles"],
                1, "The extended region of the Ramachandran plot contains plenty of residues that pair with nothing. Here a dihedral rule put 13 ubiquitin residues in the sheet box that the depositors did not call sheet."),
        mo.md("## Limits"), ui.limitations("39"),
        mo.accordion({"Exercises": mo.md("""
    1. **Crystal contacts.** 1UBI's file carries the crystal symmetry in its CRYST1 record. Generate the symmetry copies of the molecule and find which residues are within 4 Å of a neighbouring copy. Are the residues where the two flexibility measures disagree among them?
    2. **A fairer RMSD.** Fit the crystal and each NMR model using only residues 1 to 70, then report the deviation of residues 71 to 76 separately. How much of the all-atom RMSD came from the tail?
    3. **The contact map as a fingerprint.** Compute the contact maps of all fifteen NMR models and the crystal, and measure how often each contact is present. Which contacts are in every model, and do they correspond to the beta sheet?
    4. **Secondary structure properly.** Implement the hydrogen-bond energy that DSSP uses (the electrostatic term between backbone C=O and N-H, with the hydrogen placed geometrically) and reassign ubiquitin. Does the agreement with the depositors rise above the dihedral rule's?
    5. **The predicted structure.** Fetch the AlphaFold model for human polyubiquitin (UniProt P0CG48), take its first 76 residues, superpose it on 1UBI, and compare its per-residue pLDDT with both flexibility measures here. Which does pLDDT track more closely?
    """)}),
    ])


@app.cell
def _():
    from seqlab.projects import panel

    form39, view39 = panel.editor("P39")
    view39
    return form39, panel


@app.cell
def _(form39, panel):
    panel.result("P39", form39)


if __name__ == "__main__":
    app.run()
