"""FBCSP + SVM on the GuessTheMusic task, with the 125 Hz data.

Task (Sonawane et al. 2020): 12-way song identification from 1 s windows of EEG, all 20
participants pooled. They report 84.96% (frequency-domain CNN) when windows are split at random
(70/30), ~8% for the time-domain CNN, and 7.7% (chance 8.3%) when 5 participants are held out.

Here: the 12-song 125 Hz cache (normalised per listener and channel), first 5 s and last 2 s of
each song dropped, consecutive 1 s windows (125 samples). Standard FBCSP filter bank of nine 4 Hz
bands from 4 to 40 Hz; per band a 12-component CSP (shrinkage 0.05, log-variance), features
concatenated, standardised, RBF SVM (MOABB's FilterBank(CSP) -> SVM design).

Protocols (the CSP and the SVM are fit on the training windows only):
  random windows     stratified random 70/30 split of all windows (the paper's main setting;
                     test windows have neighbours from the same recording in training);
  temporal blocks    all participants in training, but train on the first part of each recording
                     and test on its last 20% after a gap (no neighbouring windows shared).
Held-out participants (the paper's cross-participant setting) are deliberately not run.

Run:  uv run python experiments/fbcsp_guessthemusic/fbcsp_guessthemusic.py
Needs the cache: uv run python -m sandbox.preprocess.music_cache --fs 125
Writes artifacts/results.txt next to this file.
"""

import argparse

import mne
import numpy as np
from joblib import Parallel, delayed
from mne.decoding import CSP
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sandbox.paths import artifact_dir
from sandbox.preprocess.music_cache import CACHE_FULL, SONGS, TRIM_END_S, TRIM_START_S, bandpass, load_song

ARTIFACTS = artifact_dir(__file__)
FS = CACHE_FULL.fs
BANDS = [(lo, lo + 4) for lo in range(4, 40, 4)]
WIN = int(FS)  # 1 s
N_COMP, REG = 12, 0.05
GAP = 4  # windows between train and test in the temporal protocol
CHANCE = 1 / len(SONGS)


def band_windows(lo=None, hi=None):
    """All windows (n, 128, WIN) of every listener and song, with song, listener, position labels."""
    start, end = round(TRIM_START_S * FS), round(TRIM_END_S * FS)
    X, y, subj, pos = [], [], [], []
    for s, num in enumerate(SONGS):
        x = load_song(num, cache=CACHE_FULL)
        if lo is not None:
            x = bandpass(x, lo, hi, fs=FS)
        x = x[:, :, start : x.shape[2] - end]
        n = x.shape[2] // WIN
        w = x[:, :, : n * WIN].reshape(x.shape[0], x.shape[1], n, WIN).transpose(0, 2, 1, 3)
        X.append(w.reshape(-1, x.shape[1], WIN).astype(np.float32))
        y.append(np.full(len(w) * n, s))
        subj.append(np.repeat(np.arange(len(w)), n))
        pos.append(np.tile(np.arange(n), len(w)))
    return np.concatenate(X), np.concatenate(y), np.concatenate(subj), np.concatenate(pos)


def protocols(y, subj, pos):
    """{name: [(train mask, test mask), ...]}."""
    n = len(y)
    idx = np.arange(n)
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)
    random_split = (np.isin(idx, tr), np.isin(idx, te))
    train, test = np.zeros(n, bool), np.zeros(n, bool)
    for s in np.unique(subj):
        for c in np.unique(y):
            rec = np.where((subj == s) & (y == c))[0]
            k = len(rec)
            n_test, n_val = int(round(0.20 * k)), int(round(0.15 * k))
            test[rec[k - n_test :]] = True
            train[rec[: k - n_test - GAP - n_val - GAP]] = True
    return {
        "random windows (70/30)": [random_split],
        "temporal blocks (all participants seen)": [(train, test)],
    }


def csp_features(lo, hi, masks):
    """Per protocol fold: log-variances of every window from a CSP fit on that fold's training windows."""
    X, y, _, _ = band_windows(lo, hi)
    out = {}
    for name, folds in masks.items():
        out[name] = []
        for train, _ in folds:
            c = CSP(n_components=N_COMP, reg=REG, log=True).fit(X[train].astype(np.float64), y[train])
            F = np.concatenate([c.transform(X[k : k + 2000].astype(np.float64)) for k in range(0, len(X), 2000)])
            out[name].append(np.clip(np.nan_to_num(F, neginf=-50, posinf=50), -50, 50).astype(np.float32))
    print(f"  CSP fitted for band {lo}-{hi} Hz in every fold of every protocol", flush=True)
    return out


def classify(F, y, train, test):
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)).fit(F[train], y[train])
    return float(np.mean(clf.predict(F[test]) == y[test]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    _, y, subj, pos = band_windows()
    masks = protocols(y, subj, pos)
    out(f"{len(y)} windows of ~1 s ({subj.max() + 1} listeners, {len(SONGS)} songs); filter bank {BANDS[0][0]}-{BANDS[-1][1]} Hz in {len(BANDS)} bands; chance {CHANCE:.3f}\n")
    per_band = Parallel(n_jobs=args.jobs)(delayed(csp_features)(lo, hi, masks) for lo, hi in BANDS)

    out("protocol                                  accuracy (folds)                          reference in the GuessTheMusic paper")
    refs = {"random windows (70/30)": "84.96% (frequency-domain CNN)", "temporal blocks (all participants seen)": "not tested"}
    for name, folds in masks.items():
        accs = Parallel(n_jobs=args.jobs)(
            delayed(classify)(np.concatenate([pb[name][k] for pb in per_band], axis=1), y, tr, te) for k, (tr, te) in enumerate(folds)
        )
        out(f"{name:<42}{np.mean(accs):>7.3f}  {[round(a, 3) for a in accs]}  {refs[name]}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
