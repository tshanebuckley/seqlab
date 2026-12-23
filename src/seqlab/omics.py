"""Loaders for the proteomics, metabolomics and multi-omics datasets."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import data


def _rda(name):
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # rdata warns about R classes it does not know; the numbers are read all the same
        return rdata.read_rda(str(data.fetch(name)))


def load_mtbls79():
    """Direct-infusion mass spectrometry of cow and sheep heart extracts (MetaboLights MTBLS79).
    Returns (intensities: samples x features, with m/z as column names; sample table with class, batch and run order)."""
    se = _rda("mtbls79")["MTBLS79"]
    values = np.asarray(se.assays.data.listData[0] if isinstance(se.assays.data.listData, list) else list(se.assays.data.listData.values())[0], float)
    col = se.colData; meta = pd.DataFrame({str(k): np.asarray(v) for k, v in col.listData.items()}, index=np.asarray(col.rownames).astype(str))
    X = pd.DataFrame(values.T, index=meta.index, columns=np.round(np.asarray(se.NAMES, float), 5))
    meta = meta.rename(columns={"Batch": "batch", "Class": "group", "Class2": "animal"}).drop(columns="Sample_Rep"); meta["batch"] = meta.batch.astype(int); meta["order"] = np.arange(len(meta))
    return X, meta


def load_breast_tcga():
    """150 breast tumours from TCGA with three kinds of measurement (mixOmics' breast.TCGA training set).
    Returns ({'mrna': samples x 200, 'mirna': samples x 184, 'protein': samples x 142}, subtype), and the same for the 70 test tumours (no protein)."""
    d = _rda("breast_tcga")["breast.TCGA"]
    def part(p):
        blocks = {str(k): pd.DataFrame(np.asarray(v), index=np.asarray(v.coords[v.dims[0]]).astype(str), columns=np.asarray(v.coords[v.dims[1]]).astype(str)) for k, v in p.items() if k != "subtype"}
        return blocks, pd.Series(np.asarray(p["subtype"]).astype(str), index=next(iter(blocks.values())).index, name="subtype")
    return part(d["data.train"]), part(d["data.test"])


def load_nutrimouse():
    """40 mice, two genotypes x five diets: expression of 120 liver genes and concentrations of 21 liver fatty acids (Martin et al. 2007)."""
    d = _rda("nutrimouse")["nutrimouse"]
    meta = pd.DataFrame({"genotype": np.asarray(d["genotype"]).astype(str), "diet": np.asarray(d["diet"]).astype(str)}, index=d["gene"].index.astype(str))
    tidy = lambda f: f.set_axis(meta.index).set_axis(f.columns.astype(str), axis=1)
    return tidy(d["gene"]), tidy(d["lipid"]), meta


def load_cptac():
    """MaxQuant peptide table of CPTAC study 6, lab 3: 48 human UPS1 proteins spiked into yeast at two concentrations, three runs each.
    Returns (log2 intensities: peptides x 6 runs, NaN where not measured; protein of each peptide; True where that protein is a spiked UPS protein)."""
    p = pd.read_csv(data.fetch("cptac_peptides"), sep="\t", low_memory=False)
    p = p[p["Reverse"].isna() & p["Potential contaminant"].isna()].set_index("Sequence")
    cols = [c for c in p.columns if c.startswith("Intensity ")]
    X = np.log2(p[cols].replace(0, np.nan)); X.columns = [c.split()[-1] for c in cols]
    protein = p["Leading razor protein"]
    return X, protein, protein.str.contains("ups", case=False)
