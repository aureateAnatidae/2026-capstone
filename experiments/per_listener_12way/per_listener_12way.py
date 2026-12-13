"""Per-listener 12-way song classification, on the GuessTheMusic task, under leaky and leak-free splits.

One model per listener, trained and tested on that listener's own recordings (12 songs, 1 s windows
at 125 Hz, first 5 s and last 2 s of each song dropped, consecutive non-overlapping windows).
Chance is 1/12 = 8.3%. Three splits of each listener's windows:

  random 70/30            stratified random split (the GuessTheMusic paper's protocol; test windows
                          have neighbours from the same recording in training);
  random, temporal sizes  random split with exactly as many training and test windows as the temporal
                          split, so that the difference to it is not due to less training data;
  temporal blocks         train on the first part of each recording, test on its last 20% after a gap
                          of 2 windows (a validation-sized hole of 15% and another gap are also left
                          out, as in the other experiments), so test windows share no neighbours.

Models:
  lr     logistic regression (C=0.1, standardised features) on log band power of every channel in
         15 bands (1-4 Hz, then 4 Hz wide bands up to 60 Hz): 128 x 15 = 1920 features;
  fbcsp  MOABB-style FilterBank(CSP) -> RBF SVM, nine 4 Hz bands from 4 to 40 Hz, 12 CSP components
         per band (shrinkage 0.05), as in experiments/fbcsp_guessthemusic.

The pooled counterpart (all listeners in one model) is experiments/fbcsp_guessthemusic.

Run:  uv run python experiments/per_listener_12way/per_listener_12way.py [--listeners 1 2 3] [--jobs 6]
Needs the cache: uv run python -m sandbox.preprocess.music_cache --fs 125
Writes artifacts/results.txt next to this file.
"""

import argparse
import time

import mne
import numpy as np
from joblib import Parallel, delayed
from mne.decoding import CSP
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sandbox.paths import artifact_dir
from sandbox.preprocess.music_cache import N_SUBJECTS, SONGS
from sandbox.preprocess.windows import BANDS, FS, SPLITS, band_windows, log_power, make_splits, recordings, song_labels

ARTIFACTS = artifact_dir(__file__)
CSP_BANDS = [b for b in BANDS if 4 <= b[0] and b[1] <= 40]
N_COMP, REG, C_LR = 12, 0.05, 0.1
CHANCE = 1 / len(SONGS)


def accuracy(model, F, y, train, test):
    return float(np.mean(model.fit(F[train], y[train]).predict(F[test]) == y[test]))


def run_listener(listener, models):
    recs = recordings(listener)
    y = song_labels(recs)
    splits = make_splits(y)
    out = {s: {} for s in SPLITS}
    power, csp_feats = [], {s: [] for s in SPLITS}
    for lo, hi in BANDS:
        W = band_windows(recs, lo, hi)
        power.append(log_power(W))
        if "fbcsp" in models and (lo, hi) in CSP_BANDS:
            for s, (train, _) in splits.items():
                c = CSP(n_components=N_COMP, reg=REG, log=True).fit(W[train], y[train])
                csp_feats[s].append(np.nan_to_num(c.transform(W), neginf=-50, posinf=50))
    if "lr" in models:
        F = np.concatenate(power, axis=1)
        for s, (train, test) in splits.items():
            out[s]["lr"] = accuracy(make_pipeline(StandardScaler(), LogisticRegression(C=C_LR, max_iter=2000)), F, y, train, test)
    if "fbcsp" in models:
        for s, (train, test) in splits.items():
            out[s]["fbcsp"] = accuracy(make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)), np.concatenate(csp_feats[s], axis=1), y, train, test)
    return out, len(y), {s: (int(a.sum()), int(b.sum())) for s, (a, b) in splits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listeners", type=int, nargs="+", default=list(range(1, N_SUBJECTS + 1)))
    ap.add_argument("--models", nargs="+", default=["lr", "fbcsp"], choices=["lr", "fbcsp"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-save", action="store_true", help="do not write results.txt (for trial runs)")
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    t = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(run_listener)(i, args.models) for i in args.listeners)
    n_win, sizes = res[0][1], res[0][2]
    out(f"{len(args.listeners)} listeners, 12 songs, 1 s windows at {FS:.0f} Hz (listener {args.listeners[0]}: {n_win} windows); chance {CHANCE:.3f}; {time.time() - t:.0f} s")
    out("train/test windows for listener " + str(args.listeners[0]) + ": " + ", ".join(f"{s}: {a}/{b}" for s, (a, b) in sizes.items()) + "\n")
    out(f"{'model':<7}{'split':<24}{'mean':>7}{'sd':>7}{'min':>6}{'max':>6}  above chance   Wilcoxon p   per listener")
    for m in args.models:
        for s in SPLITS:
            a = np.array([r[0][s][m] for r in res])
            p = stats.wilcoxon(a - CHANCE, alternative="greater").pvalue if len(a) > 5 else float("nan")
            out(f"{m:<7}{s:<24}{a.mean():>7.3f}{a.std(ddof=1) if len(a) > 1 else 0:>7.3f}{a.min():>6.2f}{a.max():>6.2f}  {(a > CHANCE).sum():>3}/{len(a):<9}{p:>10.4f}   {np.round(a, 2).tolist()}")
    if len(args.models) == 2:
        out("\nmean accuracy of the two models, same split: " + "; ".join(f"{s}: lr {np.mean([r[0][s]['lr'] for r in res]):.3f} vs fbcsp {np.mean([r[0][s]['fbcsp'] for r in res]):.3f}" for s in SPLITS))
    if not args.no_save:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
