"""P41: finding features in LC-MS runs and aligning runs. Two real runs, and the features OpenMS found in them."""
import re

import numpy as np
from .. import data, io
from .core import cases, project

P = project("P41", "Find and align LC-MS features",
            "Before any statistics, an LC-MS run has to be turned into a table of features: a mass, a retention time and an amount. Write the pieces of a feature finder, "
            "run it on a real file, compare with what OpenMS found, and estimate the retention-time shift between runs.", "41_lcms_features")


def load_run(name="metab_mzml"):
    """MS1 scans of a run and their retention times in seconds."""
    scans = [s for s in io.read_mzml(data.fetch(name)) if s["level"] == 1]; return scans, np.array([s["rt"] for s in scans])


def openms_features(name="metab_features_1"):
    """Features found by OpenMS: an array with columns m/z, retention time, intensity."""
    text = open(data.fetch(name), encoding="latin-1").read()
    return np.array([(float(m[2]), float(m[1]), float(m[3])) for m in re.finditer(r'<feature id="[^"]+">\s*<position dim="0">([\d.]+)</position>\s*<position dim="1">([\d.]+)</position>\s*<intensity>([\d.e+-]+)</intensity>', text)])


def _xic_cases(): s, rt = load_run(); return [(s, 427.3029, 10), (s, 445.3139, 5), (s, 300.2031, 20), (s[:20], 999.0, 10)]


@P.task(3, "`scans` is a list of spectra (each a dictionary with arrays 'mz' and 'intensity'). Return the extracted ion chromatogram of `mz`: for every scan, the summed intensity of its peaks within `ppm` parts per million of that mass.",
        "The window is |peak − mz| / mz × 1e6 ≤ ppm. One number per scan, zero where nothing is found.", cases(lambda *a: extract_chromatogram(*a), _xic_cases, label=lambda a: f"m/z {a[1]}, {a[2]} ppm, {len(a[0])} scans"))
def extract_chromatogram(scans, mz, ppm):
    return np.array([s["intensity"][np.abs(s["mz"] - mz) / mz * 1e6 <= ppm].sum() for s in scans])


def _peak_cases():
    x = np.arange(60.0); g = lambda c, w, h: h * np.exp(-0.5 * ((x - c) / w) ** 2)
    return [(g(30, 4, 100), 30), (g(20, 2, 50) + g(40, 3, 80), 40), (g(5, 6, 10), 5), (np.r_[0, 1, 5, 9, 10, 9, 5, 1, 0.0], 4), (np.ones(10), 3)]


@P.task(3, "Given a chromatogram and the index of a peak's apex, return (left, right): the indices of the outermost points on each side that are still at or above half the apex height, walking outwards from the apex.",
        "Step left while the next point is at least half the apex value, then the same to the right. Their distance is the full width at half maximum, in scans.",
        cases(lambda *a: half_height_bounds(*a), _peak_cases, same=lambda x, y: tuple(map(int, x)) == tuple(map(int, y)), label=lambda a: f"{len(a[0])} points, apex at {a[1]}"))
def half_height_bounds(intensity, apex):
    half = intensity[apex] / 2; lo = hi = apex
    while lo > 0 and intensity[lo - 1] >= half: lo -= 1
    while hi < len(intensity) - 1 and intensity[hi + 1] >= half: hi += 1
    return lo, hi


@P.task(2, "Return the area under a chromatographic peak between scan indices `lo` and `hi` (both included), by the trapezoid rule on the retention times.", "np.trapezoid(intensity[lo:hi + 1], rt[lo:hi + 1]). Scans are not evenly spaced, so a plain sum is not the area.",
        cases(lambda *a: peak_area(*a), lambda: [(np.array([0.0, 1.0, 2.5, 3.0, 5.0]), np.array([0.0, 4.0, 10.0, 4.0, 0.0]), 0, 4), (np.array([0.0, 1.0, 2.5, 3.0, 5.0]), np.array([0.0, 4.0, 10.0, 4.0, 0.0]), 1, 3), (np.arange(5.0), np.ones(5), 2, 2)]))
def peak_area(rt, intensity, lo, hi):
    return float(np.trapezoid(intensity[lo:hi + 1], rt[lo:hi + 1]))


def build_traces(scans, ppm=10, min_scans=5, gap=1, min_height=1e4):
    """Mass traces: runs of peaks with the same m/z (within ppm of the trace's running mean) in consecutive scans, at most `gap` scans missing.
    Returns a list of dictionaries with 'scans', 'mz' and 'intensity' (lists, one entry per peak)."""
    done, active = [], []
    for k, s in enumerate(scans):
        mz, inten = s["mz"], s["intensity"]; used = np.zeros(len(active), bool); new = []
        if active:
            mean = np.array([a["mean"] for a in active]); order = np.argsort(mean); srt = mean[order]
            i = np.clip(np.searchsorted(srt, mz), 1, len(srt) - 1) if len(srt) > 1 else np.zeros(len(mz), int)
            nearest = np.where(np.abs(srt[i - 1] - mz) < np.abs(srt[i] - mz), i - 1, i) if len(srt) > 1 else i
            for p in np.argsort(-inten):                                        # the strongest peaks choose first
                j = order[nearest[p]]
                if not used[j] and abs(mean[j] - mz[p]) / mz[p] * 1e6 <= ppm:
                    a = active[j]; used[j] = True; a["scans"].append(k); a["mz"].append(float(mz[p])); a["intensity"].append(float(inten[p])); a["mean"] += (mz[p] - a["mean"]) / len(a["mz"])
                else: new.append(dict(mean=float(mz[p]), scans=[k], mz=[float(mz[p])], intensity=[float(inten[p])]))
        else: new = [dict(mean=float(m), scans=[k], mz=[float(m)], intensity=[float(i)]) for m, i in zip(mz, inten)]
        keep = []
        for a in active:
            if k - a["scans"][-1] <= gap: keep.append(a)
            elif len(a["mz"]) >= min_scans and max(a["intensity"]) >= min_height: done.append(a)
        active = keep + new
    return done + [a for a in active if len(a["mz"]) >= min_scans and max(a["intensity"]) >= min_height]


def recall(found, truth, ppm=10, seconds=20):
    """Share of the rows of `truth` (m/z, time, …) that have a row of `found` within the tolerances."""
    return float(np.mean([np.any((np.abs(found[:, 0] - m) / m * 1e6 <= ppm) & (np.abs(found[:, 1] - t) <= seconds)) for m, t in truth[:, :2]]))


def _finder(fn):
    scans, rt = load_run(); truth = openms_features(); got = np.asarray(fn(scans, rt), float)
    if got.ndim != 2 or got.shape[1] < 3: return 0.0, f"Expected an array with columns m/z, retention time, height; got shape {got.shape}."
    if len(got) > 5000: return 0.0, f"{len(got):,} features. Reporting every peak finds everything and means nothing: keep traces that last several scans and rise well above the noise."
    r = recall(got, truth)
    return (1.0 if r >= 0.75 else 0.5 if r >= 0.5 else 0.0), f"You report {len(got):,} features. {r:.0%} of the {len(truth)} features that OpenMS found in this run have one of yours within 10 ppm and 20 seconds (full marks from 75%)."


@P.task(7, "Find the features of a run. `scans` are the MS1 spectra and `rt` their retention times. Return an array with one row per feature and columns m/z, retention time of the apex, apex height. "
           "The grader compares with the features OpenMS found in the same real file.",
        "Build mass traces first (seqlab.projects.p41.build_traces links peaks of the same m/z across consecutive scans). For each trace report its intensity-weighted mean m/z, and the retention time and height of its highest point.", _finder)
def find_features(scans, rt):
    out = []
    for a in build_traces(scans):
        top = int(np.argmax(a["intensity"])); out.append((np.average(a["mz"], weights=a["intensity"]), rt[a["scans"][top]], a["intensity"][top]))
    return np.array(out)


def _warp(fn):
    worst = 0; rows = []
    for seed, (slope, shift) in enumerate(((1.0, 12.0), (1.03, -20.0), (0.98, 5.0))):
        r = np.random.default_rng(seed); a = np.sort(r.uniform(100, 900, 300)); b = slope * a + shift + r.normal(0, 1.5, 300); wrong = r.random(300) < 0.25; b[wrong] = r.uniform(100, 900, wrong.sum())
        s, i = fn(a.copy(), b.copy()); err = np.abs((s * a + i) - (slope * a + shift)).max(); worst = max(worst, err); rows.append(f"largest error {err:.1f} s")
    return (1.0 if worst < 3 else 0.5 if worst < 8 else 0.0), "Simulated pairs of retention times, a quarter of them mismatched. " + "; ".join(rows) + ". Full marks below 3 seconds. Ordinary least squares is pulled away by the mismatches."


@P.task(5, "`rt_a` and `rt_b` are retention times of features matched between two runs by their mass. Some matches are wrong. Return (slope, intercept) of a straight line rt_b ≈ slope · rt_a + intercept that the wrong matches do not distort.",
        "RANSAC works even when nearly half the matches are wrong: many times, draw two pairs at random, take the line through them, and count the pairs within 3 seconds of it. Keep the line with the most support, then fit its supporters by least squares. Retention times never run backwards or stretch much, so reject slopes far from 1.", _warp)
def fit_alignment(rt_a, rt_b):
    rng = np.random.default_rng(0); best, support = (1.0, float(np.median(rt_b - rt_a))), -1
    for _ in range(500):                                                       # RANSAC: a line through two random pairs, judged by how many pairs lie within 3 seconds of it
        i, j = rng.choice(len(rt_a), 2, replace=False)
        if abs(rt_a[i] - rt_a[j]) < 30: continue
        slope = (rt_b[i] - rt_b[j]) / (rt_a[i] - rt_a[j]); intercept = rt_b[i] - slope * rt_a[i]; n = int((np.abs(rt_b - (slope * rt_a + intercept)) <= 3).sum())
        if 0.8 < slope < 1.25 and n > support: best, support = (slope, intercept), n
    slope, intercept = best
    for _ in range(2):                                                         # then least squares on the supporters of the best line
        keep = np.abs(rt_b - (slope * rt_a + intercept)) <= 3
        if keep.sum() >= 3: slope, intercept = np.polyfit(rt_a[keep], rt_b[keep], 1)
    return float(slope), float(intercept)
