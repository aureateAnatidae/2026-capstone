"""Silence-segment control for the EEGNet song classifier.

Each recording is a 10 s lead-in (no music) followed by the song. The lead-in
has no musical content, so a model that scores above chance on it is reading
something about the *session* (impedance, cap placement, subject state), not the
music.

Procedure
    1. Preprocess each full recording (drop Cz, EOG-ICA, band-pass, notch), and
       only then split it into lead-in [0, 10) s and music [10, end) s. Filtering
       first matters: a 0.1 Hz high-pass FIR is ~30 s long and cannot be applied
       to a 10 s segment.
    2. Train EEGNet on music windows, with a temporal (leakage-free) split.
    3. Without retraining, predict the song on the lead-in windows of the same
       sessions and compare against a session-level permutation null.

Run:  uv run python -m sandbox.control_silence
"""

import argparse
import json
import logging
from pathlib import Path

import mne
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from skorch.dataset import Dataset

from sandbox.config import SONG_NAMES
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import scale_to_microvolts
from sandbox.preprocess.reduce_eog import reduce_eog
from sandbox.train import eeg_classifier, eegnet_model

logger = logging.getLogger(__name__)

LEAD_IN_S = 10.0
WINDOW_S = 2.0

# Temporal split of the music: [ train | gap | val | gap | test ]
TEST_FRAC = 0.20
VAL_FRAC = 0.15
GAP_WINDOWS = 2

CACHE_DIR = Path("data/cache")
CACHE = CACHE_DIR / "control_silence_windows.npz"


def temporal_split_labels(n: int) -> np.ndarray:
    """0=train, 1=val, 2=test, -1=dropped (gap) for one recording's n windows."""
    n_test = int(round(TEST_FRAC * n))
    n_val = int(round(VAL_FRAC * n))
    test_start = n - n_test
    val_end = test_start - GAP_WINDOWS
    val_start = val_end - n_val
    train_end = val_start - GAP_WINDOWS
    labels = np.full(n, -1, dtype=int)
    labels[:train_end] = 0
    labels[val_start:val_end] = 1
    labels[test_start:] = 2
    return labels


def _windows(raw: mne.io.BaseRaw) -> np.ndarray:
    ep = mne.make_fixed_length_epochs(
        raw, duration=WINDOW_S, overlap=0.0, preload=True, verbose=False
    )
    return ep.get_data().astype(np.float32)


def build_windows(subject_slice: slice = slice(0, 1)) -> dict:
    """Preprocess whole recordings, then cut lead-in and music windows."""
    df = LoadMUSIN_G(subject_slice=subject_slice)

    lead_X, lead_song, lead_idx = [], [], []
    music_X, music_song, music_split = [], [], []
    for _, row in df.iterrows():
        raw = row["raw"]
        raw.drop_channels("Cz", on_missing="ignore")
        reduce_eog(raw)
        raw.filter(0.1, 60, verbose=False)
        raw.notch_filter(freqs=50, verbose=False)

        lead = scale_to_microvolts(raw.copy().crop(0.0, LEAD_IN_S, include_tmax=False))
        music = scale_to_microvolts(raw.copy().crop(LEAD_IN_S))

        lw, mw = _windows(lead), _windows(music)
        assert len(lw) == int(LEAD_IN_S // WINDOW_S), f"lead-in windows: {len(lw)}"

        lead_X.append(lw)
        lead_song += [row["song_name"]] * len(lw)
        lead_idx += list(range(len(lw)))
        music_X.append(mw)
        music_song += [row["song_name"]] * len(mw)
        music_split.append(temporal_split_labels(len(mw)))
        logger.info(
            "%s: %d lead-in windows, %d music windows", row["song_name"], len(lw), len(mw)
        )

    return dict(
        lead_X=np.concatenate(lead_X),
        lead_song=np.array(lead_song),
        lead_idx=np.array(lead_idx),
        music_X=np.concatenate(music_X),
        music_song=np.array(music_song),
        music_split=np.concatenate(music_split),
    )


def load_or_build(rebuild: bool) -> dict:
    if CACHE.exists() and not rebuild:
        logger.info("Loading cached windows from %s", CACHE)
        with np.load(CACHE, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    data = build_windows()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **data)
    return data


def permutation_null(pred, proba, y, n_perm, rng):
    """Observed vs null for window-level and session-level accuracy.

    The model's predictions stay fixed; only the song label assigned to each lead-in
    *session* is permuted (all of a session's windows move together), so correlation
    between windows of the same session is respected. y is the encoded song, one
    session per song, so a permutation pi relabels class c as pi[c].
    """
    k = proba.shape[1]
    agg_pred = np.array([proba[y == c].mean(axis=0).argmax() for c in range(k)])

    obs_win = float(np.mean(pred == y))
    obs_ses = int(np.sum(agg_pred == np.arange(k)))
    null_win = np.empty(n_perm)
    null_ses = np.empty(n_perm)
    for i in range(n_perm):
        pi = rng.permutation(k)
        null_win[i] = np.mean(pred == pi[y])
        null_ses[i] = np.sum(agg_pred == pi)
    p_win = (1 + np.sum(null_win >= obs_win)) / (1 + n_perm)
    p_ses = (1 + np.sum(null_ses >= obs_ses)) / (1 + n_perm)
    return dict(
        n_windows=int(len(y)),
        window_acc=obs_win,
        window_null_mean=float(null_win.mean()),
        window_p=float(p_win),
        sessions_correct=obs_ses,
        sessions_null_mean=float(null_ses.mean()),
        sessions_p=float(p_ses),
    )


def run_seed(data, le, seed, n_perm, rng):
    X, y = data["music_X"], le.transform(data["music_song"])
    split = data["music_split"]
    Xtr, ytr = X[split == 0], y[split == 0]
    Xva, yva = X[split == 1], y[split == 1]
    Xte, yte = X[split == 2], y[split == 2]

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = eegnet_model(X, y)
    clf = eeg_classifier(model, valid_ds=Dataset(Xva, yva))
    clf.set_params(verbose=0)
    clf.fit(Xtr, ytr)

    k = len(le.classes_)
    out = dict(
        seed=seed,
        final_train_acc=float(np.mean(clf.predict(Xtr) == ytr)),
        final_val_acc=float(clf.history[-1, "valid_acc"]),
        music_test_acc=float(np.mean(clf.predict(Xte) == yte)),
        music_test_majority_baseline=float(np.bincount(yte, minlength=k).max() / len(yte)),
        music_test_pred_hist=np.bincount(clf.predict(Xte), minlength=k).tolist(),
    )

    ly = le.transform(data["lead_song"])
    lp = clf.predict_proba(data["lead_X"])
    lpred = lp.argmax(axis=1)
    out["lead_pred_hist"] = np.bincount(lpred, minlength=k).tolist()
    # Predicted class index for each of a session's lead-in windows, keyed by true song
    out["lead_pred_by_session"] = {
        str(le.classes_[c]): lpred[ly == c].tolist() for c in range(k)
    }
    out["lead_all"] = permutation_null(lpred, lp, ly, n_perm, rng)

    keep = data["lead_idx"] >= 1  # drop first 2 s (eyes-closing beep / transient)
    out["lead_drop_first_2s"] = permutation_null(
        lpred[keep], lp[keep], ly[keep], n_perm, rng
    )
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="ignore cached windows")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()

    data = load_or_build(args.rebuild)
    le = LabelEncoder().fit(list(SONG_NAMES.values()))
    split = data["music_split"]
    logger.info(
        "music windows: train=%d val=%d test=%d dropped=%d | lead-in windows=%d | "
        "X shapes music %s lead %s",
        (split == 0).sum(),
        (split == 1).sum(),
        (split == 2).sum(),
        (split == -1).sum(),
        len(data["lead_X"]),
        data["music_X"].shape,
        data["lead_X"].shape,
    )
    assert data["lead_X"].shape[1:] == data["music_X"].shape[1:]

    rng = np.random.default_rng(0)
    results = []
    for seed in args.seeds:
        logger.info("=== seed %d ===", seed)
        r = run_seed(data, le, seed, args.n_perm, rng)
        results.append(r)
        logger.info(json.dumps(r, indent=1))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "control_silence_results.json").write_text(json.dumps(results, indent=1))
    logger.info("classes (alphabetical): %s", list(le.classes_))


if __name__ == "__main__":
    main()
