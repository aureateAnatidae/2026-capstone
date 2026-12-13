"""Pooled 12-way song classification in two stages: identify the listener, then use that listener's model.

All 20 listeners' windows (1 s, 125 Hz, 128 channels x 15 bands of log band power) are pooled, and
the classifier is not told who is listening:
  stage 1  20-way listener identification (logistic regression on the pooled training windows);
  stage 2  the song model of the identified listener (logistic regression trained on that listener's
           own training windows, the per-listener models of experiments/per_listener_12way).
Compared with the same stage 2 given the true listener (oracle) and with a single 12-way logistic
regression trained on the pooled windows without listener information.

Splits are the per-listener splits of sandbox.preprocess.windows.make_splits pooled over
listeners: random 70/30 (the GuessTheMusic paper's protocol) and temporal blocks (train on the
first part of each recording, test on its last 20% after a gap). Training windows of a recording
are always available to the model, so stage 1 can recognise a listener by their recordings of these
songs. To check that it recognises listeners and not just recordings, stage 1 is also trained on 11
songs and tested on the held-out song (windows of a recording never seen in training).

Run:  uv run python experiments/pooled_two_stage/pooled_two_stage.py
Needs the cache: uv run python -m sandbox.preprocess.music_cache --fs 125
Writes artifacts/results.txt next to this file.
"""

import argparse
import time

import mne
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sandbox.paths import artifact_dir
from sandbox.preprocess.music_cache import N_SUBJECTS, SONGS
from sandbox.preprocess.windows import SPLITS, band_power_features, make_splits, recordings, song_labels

ARTIFACTS = artifact_dir(__file__)
C_LR = 0.1
USED = [SPLITS[0], SPLITS[2]]
HELD_OUT_SONGS = [1, 9, 10]  # song numbers for the check that stage 1 identifies listeners, not recordings
CHANCE_SONG, CHANCE_LISTENER = 1 / len(SONGS), 1 / N_SUBJECTS


def listener_data(i):
    recs = recordings(i)
    y = song_labels(recs)
    return band_power_features(recs).astype(np.float32), y, make_splits(y)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_LR, max_iter=500))


def routed_predict(models, X, listener):
    """Predict each window's song with the model of the listener given for that window."""
    pred = np.empty(len(X), int)
    for j in np.unique(listener):
        m = listener == j
        pred[m] = models[j].predict(X[m])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    t0 = time.time()
    data = Parallel(n_jobs=args.jobs)(delayed(listener_data)(i) for i in range(1, N_SUBJECTS + 1))
    X = np.concatenate([d[0] for d in data])
    y = np.concatenate([d[1] for d in data])
    who = np.concatenate([np.full(len(d[1]), i) for i, d in enumerate(data)])
    masks = {s: tuple(np.concatenate([d[2][s][k] for d in data]) for k in (0, 1)) for s in USED}
    out(f"{len(y)} windows, {X.shape[1]} features, {N_SUBJECTS} listeners, 12 songs; features in {time.time() - t0:.0f} s")
    out(f"chance: song {CHANCE_SONG:.3f}, listener {CHANCE_LISTENER:.3f}\n")

    out(f"{'split':<18}{'listener ID':>12}{'two-stage':>11}{'oracle ID':>11}{'pooled LR':>11}   two-stage when ID right / wrong")
    for s in USED:
        train, test = masks[s]
        id_model = lr().fit(X[train], who[train])
        who_hat = id_model.predict(X[test])
        song_models = [lr().fit(X[train & (who == j)], y[train & (who == j)]) for j in range(N_SUBJECTS)]
        two_stage = routed_predict(song_models, X[test], who_hat)
        oracle = routed_predict(song_models, X[test], who[test])
        pooled = lr().fit(X[train], y[train]).predict(X[test])
        right = who_hat == who[test]
        yt = y[test]
        out(
            f"{s:<18}{np.mean(right):>12.3f}{np.mean(two_stage == yt):>11.3f}{np.mean(oracle == yt):>11.3f}{np.mean(pooled == yt):>11.3f}"
            f"   {np.mean(two_stage[right] == yt[right]):.3f} / {np.mean(two_stage[~right] == yt[~right]) if (~right).any() else float('nan'):.3f}"
            f"  ({(~right).sum()} of {len(right)} windows misidentified)"
        )

    out("\nlistener identification on a song never seen in training (trained on the other 11 songs, all windows):")
    for num in HELD_OUT_SONGS:
        c = SONGS.index(num)
        model = lr().fit(X[y != c], who[y != c])
        out(f"  held-out song {num:>2}: {np.mean(model.predict(X[y == c]) == who[y == c]):.3f}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
