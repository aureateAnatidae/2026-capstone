"""FBCSP + SVM (MOABB's FilterBank(CSP) followed by an SVM) on the three songs.

Filter bank: 4 Hz wide bands from 4 to 60 Hz. The standard FBCSP bank is the first nine
(4-40 Hz); the rest reaches the high frequencies where much of the recording signature lives.
Per band a CSP (6 components, shrinkage 0.05, log-variance) learns spatial filters from the
training windows; the log-variances of all bands are concatenated, standardised, and classified
by an RBF SVM. Three songs (1, 9, 10), 2 s windows at 125 Hz, first 5 s and last 2 s dropped.

  within subject: train on the first part of each recording, test on its last 20% after a
                  4 s gap (windows between are dropped), one model per subject;
  across subjects: leave one subject out (CSP and SVM fit on the other 19).

Also checks that this implementation gives the same predictions as moabb.pipelines.utils.FilterBank.
For reference, logistic regression on log band power of 1 s windows gave 87.7% within subject
and 36.0% across subjects on the same task.

Run:  uv run python experiments/fbcsp_svm/fbcsp_svm.py
Writes artifacts/recordings_125hz.npz (preprocessed recordings) and artifacts/results.txt next to this file.
"""

import argparse

import mne
import numpy as np
from joblib import Parallel, delayed
from mne.decoding import CSP
from moabb.pipelines.utils import FilterBank
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sandbox.load_data import LoadMUSIN_G
from sandbox.paths import artifact_dir
from sandbox.preprocess import preprocess
from sandbox.preprocess.music_cache import CLIP, DEAD_STD_UV, TRIM_END_S, TRIM_START_S, bandpass

ARTIFACTS = artifact_dir(__file__)
SONGS = [1, 9, 10]
N_SUBJECTS = 20
FS, WIN, GAP = 125.0, 250, 2
BANDS = [(lo, lo + 4) for lo in range(4, 60, 4)]
N_STANDARD = 9
N_COMP, REG = 6, 0.05
CHANCE = 1 / 3


def build_subject(i):
    df = LoadMUSIN_G(subject_slice=slice(i - 1, i), sessions=SONGS)
    preprocess(df, plot=False)
    by_song = {int(n): r.get_data() for n, r in zip(df["song_num"], df["raw"])}
    arrays = [by_song[s] for s in SONGS]
    pooled = np.concatenate(arrays, axis=1)
    mean, std = pooled.mean(axis=1), pooled.std(axis=1)
    dead = std < DEAD_STD_UV
    std = np.where(dead, 1.0, std)
    out = []
    for a in arrays:
        x = (a - mean[:, None]) / std[:, None]
        x[dead] = 0.0
        out.append(np.clip(x, -CLIP, CLIP).astype(np.float32))
    return out


def load_recordings():
    path = ARTIFACTS / "recordings_125hz.npz"
    if not path.exists():
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        subjects = Parallel(n_jobs=4)(delayed(build_subject)(i) for i in range(1, N_SUBJECTS + 1))
        np.savez_compressed(path, **{f"s{i + 1:02d}_c{c}": a for i, arrs in enumerate(subjects) for c, a in enumerate(arrs)})
    with np.load(path) as f:
        return [[f[f"s{i:02d}_c{c}"] for c in range(len(SONGS))] for i in range(1, N_SUBJECTS + 1)]


def windows(arrays, lo=None, hi=None):
    """2 s windows (n, 128, 250) of the (optionally band-passed) recordings, labels, position in song."""
    start, end = round(TRIM_START_S * FS), round(TRIM_END_S * FS)
    X, y, pos = [], [], []
    for c, a in enumerate(arrays):
        if lo is not None:
            a = bandpass(a.astype(np.float64), lo, hi, fs=FS)
        a = a[:, start : a.shape[1] - end]
        n = a.shape[1] // WIN
        X.append(a[:, : n * WIN].reshape(a.shape[0], n, WIN).transpose(1, 0, 2))
        y += [c] * n
        pos += list(range(n))
    return np.concatenate(X).astype(np.float32), np.array(y), np.array(pos)


def temporal_masks(y, pos):
    """Train = first part of each recording, test = last 20% after a gap of GAP windows each side of a validation-sized hole."""
    train, test = np.zeros(len(y), bool), np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        n = len(idx)
        n_test, n_val = int(round(0.20 * n)), int(round(0.15 * n))
        test_start = n - n_test
        train_end = test_start - GAP - n_val - GAP
        train[idx[:train_end]] = True
        test[idx[test_start:]] = True
    return train, test


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))


def csp():
    return CSP(n_components=N_COMP, reg=REG, log=True)


def within_subject(arrays):
    y = pos = train = test = None
    feats = []
    for lo, hi in BANDS:
        X, y, pos = windows(arrays, lo, hi)
        if train is None:
            train, test = temporal_masks(y, pos)
        c = csp().fit(X[train].astype(np.float64), y[train])
        feats.append(c.transform(X.astype(np.float64)))
    out = {}
    for name, cols in (("standard bank 4-40 Hz", slice(0, N_STANDARD * N_COMP)), ("extended bank 4-60 Hz", slice(0, None))):
        F = np.concatenate(feats, axis=1)[:, cols]
        out[name] = float(np.mean(svm().fit(F[train], y[train]).predict(F[test]) == y[test]))
    for b, (lo, hi) in enumerate(BANDS):
        out[f"band {lo}-{hi}"] = float(np.mean(svm().fit(feats[b][train], y[train]).predict(feats[b][test]) == y[test]))
    return out


def moabb_check(arrays):
    """Same predictions from MOABB's FilterBank(CSP) -> SVM on the 4-D (trials, channels, time, bands) array?"""
    stack = [windows(arrays, lo, hi) for lo, hi in BANDS[:N_STANDARD]]
    X4 = np.stack([s[0] for s in stack], axis=-1).astype(np.float64)
    y, pos = stack[0][1], stack[0][2]
    train, test = temporal_masks(y, pos)
    pipe = make_pipeline(FilterBank(estimator=csp()), svm())
    pred_moabb = pipe.fit(X4[train], y[train]).predict(X4[test])
    feats = np.concatenate([csp().fit(s[0][train].astype(np.float64), y[train]).transform(s[0].astype(np.float64)) for s in stack], axis=1)
    pred_mine = svm().fit(feats[train], y[train]).predict(feats[test])
    return float(np.mean(pred_moabb == y[test])), float(np.mean(pred_mine == y[test])), bool(np.array_equal(pred_moabb, pred_mine))


def loso_band_features(arrays_all, lo, hi, n_jobs):
    """CSP log-variances of one band for every fold: (folds, windows, N_COMP)."""
    stack = [windows(arrs, lo, hi) for arrs in arrays_all]
    X = np.concatenate([s[0] for s in stack])
    y = np.concatenate([s[1] for s in stack])
    subj = np.concatenate([np.full(len(s[1]), i) for i, s in enumerate(stack)])

    def fold(t):
        tr = np.where(subj != t)[0][::2]  # every other training window is plenty for the covariances
        c = csp().fit(X[tr].astype(np.float64), y[tr])
        return np.concatenate([c.transform(X[k : k + 400].astype(np.float64)) for k in range(0, len(X), 400)])

    return Parallel(n_jobs=n_jobs)(delayed(fold)(t) for t in range(len(arrays_all))), y, subj


def across_subjects(arrays_all, n_jobs):
    per_band, y, subj = [], None, None
    for lo, hi in BANDS:
        f, y, subj = loso_band_features(arrays_all, lo, hi, n_jobs)
        per_band.append(f)
        print(f"  CSP fitted for band {lo}-{hi} Hz in all {len(f)} folds", flush=True)
    res = {"standard bank 4-40 Hz": [], "extended bank 4-60 Hz": []}
    for t in range(len(arrays_all)):
        F = np.concatenate([pb[t] for pb in per_band], axis=1)
        tr, te = subj != t, subj == t
        for name, cols in (("standard bank 4-40 Hz", slice(0, N_STANDARD * N_COMP)), ("extended bank 4-60 Hz", slice(0, None))):
            res[name].append(float(np.mean(svm().fit(F[tr][:, cols], y[tr]).predict(F[te][:, cols]) == y[te])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    arrays_all = load_recordings()
    out(f"{len(arrays_all)} subjects, songs {SONGS}, 2 s windows at {FS:.0f} Hz; chance {CHANCE:.3f}\n")

    check = moabb_check(arrays_all[0])
    out(f"check on subject 1 (standard bank): MOABB FilterBank(CSP)->SVM accuracy {check[0]:.3f}, this implementation {check[1]:.3f}, identical predictions: {check[2]}\n")

    out("=== within subject (train on the first part of each recording, test on the last 20% after a gap) ===")
    res = Parallel(n_jobs=args.jobs)(delayed(within_subject)(a) for a in arrays_all)
    for name in ("standard bank 4-40 Hz", "extended bank 4-60 Hz"):
        a = np.array([r[name] for r in res])
        out(f"{name:<24} mean {a.mean():.3f} +- {a.std(ddof=1):.3f}; subjects above 50%: {(a > 0.5).sum()}/20; range {a.min():.2f}-{a.max():.2f}; Wilcoxon vs chance p = {stats.wilcoxon(a - CHANCE, alternative='greater').pvalue:.4f}")
    out("single-band FBCSP+SVM, mean accuracy over subjects: " + ", ".join(f"{lo}-{hi}: {np.mean([r[f'band {lo}-{hi}'] for r in res]):.2f}" for lo, hi in BANDS))

    out("\n=== across subjects (leave one subject out) ===")
    cross = across_subjects(arrays_all, args.jobs)
    for name, vals in cross.items():
        a = np.array(vals)
        out(f"{name:<24} mean {a.mean():.3f} +- {a.std(ddof=1):.3f}; subjects above chance: {(a > CHANCE).sum()}/20; range {a.min():.2f}-{a.max():.2f}; t-test p = {stats.ttest_1samp(a, CHANCE, alternative='greater').pvalue:.4f}, Wilcoxon p = {stats.wilcoxon(a - CHANCE, alternative='greater').pvalue:.4f}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
