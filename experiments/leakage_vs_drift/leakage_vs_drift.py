"""How much of the drop from a random split to a temporal split is neighbour leakage, and how much is extrapolating in time?

Per-listener 12-way song identification (logistic regression, C=0.1, on the log band power of every channel in 15
bands, 1 s windows at 125 Hz; the models of experiments/per_listener_12way). Two things differ between a random split
and the temporal split of that experiment: (a) in a random split the test windows have training windows right next
to them, which share the slowly changing state of the recording (the "leak"); (b) in the temporal split the test
part is the end of each recording, so the model is tested on a part of the song, and a state of the listener, that
it has not seen (extrapolation: the music changes, and so does the listener). This script separates them.

Each recording of k windows is cut into 5 consecutive folds. A condition is a test fold j (1 = the first 20% ... 5 =
the last 20%) and a gap g: training windows must be at least g windows away from the test fold on each side (g = 0:
adjacent windows may be trained on). Fold 1 and fold 5 each have training windows on one side only (extrapolation),
folds 2-4 on both sides (interpolation). A control tests on random windows (20% of each recording, gap 0).

Training size is held fixed: for each recording, every condition trains on the same number of windows, the smallest
number available in any condition (about 56 of ~112 windows per song, a little below the temporal split's 61%), drawn
at random from the allowed windows. Test size is 20% of each recording. So differences between conditions are not
due to the amount of training data or the size of the test set.

Predictions of the two explanations:
  leak only          accuracy falls as the gap g grows, equally for interior and end folds, and the interior folds
                     fall to the level of the end fold;
  extrapolation only accuracy does not depend on g, and the end folds (1 and 5) are below the interior folds at every g.

Run:  uv run python experiments/leakage_vs_drift/leakage_vs_drift.py [--jobs 6]
Needs the cache: uv run python -m sandbox.preprocess.music_cache --fs 125
Writes artifacts/results.txt and artifacts/accuracies.json next to this file.
"""

import argparse
import json
import time

import mne
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sandbox.paths import artifact_dir
from sandbox.preprocess.music_cache import N_SUBJECTS, SONGS
from sandbox.preprocess.windows import WIN, band_power_features, recordings, song_labels

ARTIFACTS = artifact_dir(__file__)
N_FOLDS = 5
GAPS = (0, 2, 5, 10)  # windows (seconds)
C_LR = 0.1
SEED = 42
CHANCE = 1 / len(SONGS)
CONDITIONS = [("random", 0)] + [(f"fold{j}", g) for j in range(1, N_FOLDS + 1) for g in GAPS]


def allowed(k, condition, rng):
    """(test positions, allowed training positions) in a recording of k windows."""
    name, g = condition
    pos = np.arange(k)
    if name == "random":
        test = np.sort(rng.choice(k, size=int(round(k / N_FOLDS)), replace=False))
    else:
        j = int(name[-1])
        a, b = round((j - 1) * k / N_FOLDS), round(j * k / N_FOLDS)
        test = pos[a:b]
    ok = ~np.isin(pos, test)
    if name != "random":
        ok &= (pos < test[0] - g) | (pos >= test[-1] + 1 + g)
    return test, pos[ok]


def run_listener(i):
    recs = recordings(i)
    y = song_labels(recs)
    X = band_power_features(recs).astype(np.float32)
    starts = np.concatenate([[0], np.cumsum(np.bincount(y))[:-1]])  # first row of each song
    ks = np.bincount(y)
    rng = np.random.default_rng(SEED + i)
    layout = {}  # (condition) -> per song (test, allowed)
    for cond in CONDITIONS:
        layout[cond] = [allowed(k, cond, rng) for k in ks]
    n_train = [min(len(layout[c][s][1]) for c in CONDITIONS) for s in range(len(ks))]
    out = {}
    for cond in CONDITIONS:
        train, test = [], []
        for s, k in enumerate(ks):
            t, ok = layout[cond][s]
            train += list(starts[s] + rng.choice(ok, size=n_train[s], replace=False))
            test += list(starts[s] + t)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C_LR, max_iter=2000)).fit(X[train], y[train])
        out[f"{cond[0]}|{cond[1]}"] = float(model.score(X[test], y[test]))
    return out, int(sum(n_train)), int(len(y)), int(sum(len(layout[("fold3", 0)][s][0]) for s in range(len(ks))))


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return f"{d.mean():+.3f} (listeners with the first higher: {(d > 0).sum()}/{len(d)}, Wilcoxon p = {p:.4f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--listeners", type=int, nargs="+", default=list(range(1, N_SUBJECTS + 1)))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(run_listener)(i) for i in args.listeners)
    acc = {c: np.array([r[0][c] for r in res]) for c in res[0][0]}
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    n_train, n_all, n_test = res[0][1:]
    out(f"{len(args.listeners)} listeners, per-listener 12-way logistic regression on band power, chance {CHANCE:.3f}; {time.time() - t0:.0f} s")
    out(f"listener {args.listeners[0]}: {n_all} windows; every condition trains on {n_train} ({100 * n_train / n_all:.0f}%) and tests on about {n_test} (20%)\n")
    out("Accuracy, mean over listeners (sd): rows = test fold, columns = gap g (windows = seconds) between test fold and training windows")
    out(f"{'':<30}" + "".join(f"{'g = ' + str(g):>14}" for g in GAPS))
    out(f"{'random test windows':<30}" + f"{acc['random|0'].mean():>8.3f} ({acc['random|0'].std(ddof=1):.3f})")
    interior = {g: np.mean([acc[f"fold{j}|{g}"] for j in (2, 3, 4)], axis=0) for g in GAPS}
    names = {1: "fold 1 (first 20%; extrapolates)", 2: "fold 2 (interior)", 3: "fold 3 (interior)", 4: "fold 4 (interior)", 5: "fold 5 (last 20%; extrapolates)"}
    for j in range(1, N_FOLDS + 1):
        out(f"{names[j]:<30}" + "".join(f"{acc[f'fold{j}|{g}'].mean():>8.3f} ({acc[f'fold{j}|{g}'].std(ddof=1):.3f})" for g in GAPS))
        if j == 4:
            out(f"{'folds 2-4 mean (interior)':<30}" + "".join(f"{interior[g].mean():>8.3f} ({interior[g].std(ddof=1):.3f})" for g in GAPS))
    ends = {g: (acc[f"fold1|{g}"] + acc[f"fold5|{g}"]) / 2 for g in GAPS}
    out(f"{'folds 1 and 5 mean (ends)':<30}" + "".join(f"{ends[g].mean():>8.3f} ({ends[g].std(ddof=1):.3f})" for g in GAPS))

    out("\nContrasts (paired over listeners)")
    out(f"leak, short range   interior g=0 minus interior g=10:      {paired(interior[0], interior[10])}")
    out(f"leak, random windows random minus interior g=0:             {paired(acc['random|0'], interior[0])}")
    out(f"leak, end folds     ends g=0 minus ends g=10:               {paired(ends[0], ends[10])}")
    for g in (2, 10):
        out(f"extrapolation       interior minus ends, g={g:<2}:             {paired(interior[g], ends[g])}")
    out(f"extrapolation       interior g=10 minus fold 5 g=10:        {paired(interior[10], acc['fold5|10'])}")
    out(f"whole drop          random minus fold 5, g=10:              {paired(acc['random|0'], acc['fold5|10'])}")
    out(f"per listener, last fold g=2, then g=10: {np.round(acc['fold5|2'], 2).tolist()} / {np.round(acc['fold5|10'], 2).tolist()}")
    if not args.no_save:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")
        (ARTIFACTS / "accuracies.json").write_text(json.dumps({k: v.tolist() for k, v in acc.items()}))


if __name__ == "__main__":
    main()
