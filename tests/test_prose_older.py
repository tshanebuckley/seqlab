"""Numbers typed into the prose of notebooks 01 to 17 and A01 to A11, recomputed from the data or the notebook itself.

Found by listing every sentence of static text that states a result (a percentage, a count, a fold change). Each is either
checked here, or is one of these, which no test can settle:
- conventions and rules of thumb from the literature (02: unstranded libraries give about 50% antisense; 15: read-through at
  normal stop codons is mostly below 1%; 16: about 200 cells per guide; 17: contamination of 2-3%; 14: rRNA copies near
  8.2-9.0 Mb on chromosome 21);
- outcomes of interactive simulations that depend on where the reader puts the sliders (A02: searches collapse around a
  mutation rate of 0.25 and fail at 0.35; A03: errors at 0.01 with k = 91).
"""
import glob
import gzip
import importlib.util
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from seqlab import data, io

ROOT = Path(__file__).resolve().parents[1]
_cache = {}


def notebook(key):
    """Everything a notebook defines, after running it once."""
    if key not in _cache:
        warnings.simplefilter("ignore"); import matplotlib; matplotlib.use("agg")
        f = glob.glob(str(ROOT / "notebooks" / f"{key}_*.py"))[0]; spec = importlib.util.spec_from_file_location(f"nb_{key}", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _cache[key] = m.app.run()[1]
    return _cache[key]


def source(key): return Path(glob.glob(str(ROOT / "notebooks" / f"{key}_*.py"))[0]).read_text(encoding="utf-8")


def test_arithmetic_stated_in_the_text():
    assert abs(np.sqrt(0.04) - 0.20) < 1e-12                                          # 01: dispersion 0.04 means about 20% variation
    assert abs(10 ** (-20 / 10) - 0.01) < 1e-12 and abs(10 ** (-30 / 10) - 0.001) < 1e-12   # 02: Q20 and Q30
    assert abs(np.sqrt(10) - 3.2) < 0.05                                              # 04: ten mutations on 1 Mb means 10 ± 3.2
    assert 8 - 5 == 3                                                                 # 07: 8 samples, 5 coefficients, 3 degrees of freedom
    lo, hi = stats.beta.ppf([0.025, 0.975], 6, 6); assert round(lo, 2) == 0.23 and round(hi, 2) == 0.77   # 12: 5 of 10 reads methylated


def test_dataset_sizes_named_in_the_text():
    assert sum(1 for l in open(data.fetch("geuvadis_psam")) if not l.startswith("#")) == 445                    # 05
    assert all(8000 <= sum(1 for _ in io.read_bam(data.fetch(n))) <= 8200 for n in ("splice_ERR188383", "splice_ERR188428", "splice_ERR188454", "splice_ERR204916"))   # 08: about 8,100
    chroms = pd.read_csv(data.fetch("ctcf_chip"), sep="\t", header=None, usecols=[0])[0]; assert abs(len(chroms) - 5e6) < 1e5 and {"chr20", "chr21"} <= set(chroms)     # 10
    assert 460_000 < sum(1 for _ in gzip.open(data.fetch("yeast_atac"))) < 480_000                               # 11: about 470,000 aligned pairs
    assert all(pd.read_csv(data.fetch(n), sep="\t").coverage.min() >= 10 for n in ("rrbs_test1", "rrbs_test2", "rrbs_ctrl1", "rrbs_ctrl2"))   # 12
    assert abs(len(pd.read_csv(data.fetch("slamseq"), sep="\t")) - 1000) < 100                                   # 15: about 1,000 genes
    guides = pd.read_csv(data.fetch("crispr_counts"), sep="\t"); assert abs(len(guides) - 70_000) < 2000 and guides.GENE.value_counts().median() == 4   # 16
    from seqlab.projects.p28 import load_pbmc
    assert load_pbmc()[0].shape[0] == 2638                                                                       # 09 and A08 ("2,700 immune cells")


def test_simulation_settings_named_in_the_text():
    assert "np.repeat([0.45, 0.22, 0.08]" in source("06")                             # 03: true fractions 0.45, 0.22 and 0.08
    assert "events=2000, frac=0.1" in source("17")                                    # 08: 2,000 events, 10% change
    truth = notebook("22")["db_truth"]; assert len(truth) == 1000 and set(np.unique(truth)) == {-2.0, 0.0, 2.0} and abs((truth != 0).mean() - 0.10) < 0.02   # 10: 1,000 peaks, 10% change four-fold


def test_results_named_in_the_text():
    counts = notebook("15")["strand_counts"]; leak = (counts.loc["GENE1 (+)", "true"] - counts.loc["GENE1 (+)", "counted"]) / counts.loc["GENE1 (+)", "true"]
    assert 0.01 < leak < 0.03                                                         # 06: with the opposite setting a gene keeps about 2% of its reads
    sites = notebook("19")["clip_sites"]; u = (sites == 3).mean(0); mid = sites.shape[1] // 2
    assert round(u[mid], 2) == 0.39 and round(u.mean(), 2) == 0.25 and round(u[mid] / np.r_[u[:mid - 20], u[mid + 20:]].mean(), 1) == 1.6   # 14
    a, b = notebook("A05")["globin_a"], notebook("A05")["globin_b"]; assert round(sum(x == y for x, y in zip(a, b)) / len(a), 2) == 0.44   # A05
