"""
Band-power baseline: can *any* classifier tell the songs apart from EEG?

Run:  uv run python -m sandbox.baseline [--subjects 1] [--epoch-s 4] [--folds 5]

Features: log10 Welch band power per channel (delta..gamma), from the same
preprocessed 4 s epochs the EEGNet uses. Classifiers: logistic regression and
shrinkage LDA, both after standardisation.

Two cross-validation schemes are reported, plus a shuffled-label control:
  - random:     stratified K-fold over epochs (what the EEGNet run used; leaky,
                because neighbouring epochs share slow drifts)
  - time-block: every song is cut into K contiguous blocks; fold k tests on
                block k of every song. Honest estimate of within-subject decoding.
  - LOSO:       leave-one-subject-out (needs --subjects >= 2). Train on some
                subjects, test on an unseen one. Song == session within a subject,
                so a session fingerprint (electrode impedance etc.) can inflate the
                two CVs above; across subjects it cannot.
  - shuffled:   random CV with permuted labels; should sit at chance.
If time-block accuracy is ~chance (1/12 = 8.3%), the signal isn't in band power
and the EEGNet failure is a data limit, not a tuning problem.
"""

import argparse
import importlib
import logging

import mne
import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    LeaveOneGroupOut,
    PredefinedSplit,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sandbox.config import RANDOM_STATE
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess

logger = logging.getLogger(__name__)

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),  # stay clear of the 50 Hz notch / 60 Hz lowpass edge
}


def band_power(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """(n_epochs, n_chans, n_times) -> (n_epochs, n_chans * n_bands) log10 power."""
    nperseg = int(2 * sfreq)  # 0.5 Hz resolution
    freqs, psd = welch(epochs, fs=sfreq, nperseg=nperseg, axis=-1)
    feats = []
    for lo, hi in BANDS.values():
        sel = (freqs >= lo) & (freqs < hi)
        feats.append(np.log10(psd[..., sel].mean(axis=-1) + 1e-20))  # (n_ep, n_ch)
    return np.concatenate(feats, axis=1)


def make_epochs(df, epoch_s: float):
    X, y, block_pos, subj = [], [], [], []
    sfreq = None
    for _, row in df.iterrows():
        raw = row["raw"]
        sfreq = raw.info["sfreq"]
        ep = mne.make_fixed_length_epochs(
            raw.copy(), duration=epoch_s, overlap=0, verbose=False
        )
        data = ep.get_data()
        X.append(band_power(data, sfreq))
        y += [row["song_num"]] * len(data)
        subj += [row["subject"]] * len(data)
        # relative position within this recording, in [0, 1)
        block_pos.append(np.arange(len(data)) / len(data))
    return (
        np.concatenate(X),
        np.array(y),
        np.concatenate(block_pos),
        np.array(subj),
        sfreq,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--subjects", type=int, default=1, help="load first N subjects")
    parser.add_argument("--epoch-s", type=float, default=4.0)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Don't re-save the preprocessing plot as a side effect of running the baseline
    importlib.import_module("sandbox.preprocess").PLOT = False

    df = LoadMUSIN_G(subject_slice=slice(0, args.subjects))
    preprocess(df)

    X, y, pos, subj, sfreq = make_epochs(df, args.epoch_s)
    n_classes = len(np.unique(y))
    logger.info(
        f"{X.shape[0]} epochs, {X.shape[1]} features, {n_classes} classes, "
        f"chance = {1 / n_classes:.3f}"
    )

    k = args.folds
    folds = {
        "random": StratifiedKFold(k, shuffle=True, random_state=RANDOM_STATE),
        # fold id = which contiguous fifth (etc.) of the song the epoch came from
        "time-block": PredefinedSplit(np.minimum((pos * k).astype(int), k - 1)),
    }
    if len(np.unique(subj)) > 1:
        folds["LOSO"] = LeaveOneGroupOut()
    models = {
        "logreg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)
        ),
        "shrinkage LDA": lambda: make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
    }

    rng = np.random.default_rng(RANDOM_STATE)
    y_shuf = rng.permutation(y)

    print(f"\n{'model':<15}{'CV':<18}{'accuracy (mean ± sd over folds)'}")
    for mname, make in models.items():
        for cname, cv in folds.items():
            s = cross_val_score(
                make(), X, y, cv=cv, groups=subj, scoring="accuracy", n_jobs=-1
            )
            print(f"{mname:<15}{cname:<18}{s.mean():.3f} ± {s.std():.3f}")
        s = cross_val_score(
            make(), X, y_shuf, cv=folds["random"], scoring="accuracy", n_jobs=-1
        )
        print(f"{mname:<15}{'shuffled labels':<18}{s.mean():.3f} ± {s.std():.3f}")
    print(f"\nchance = {1 / n_classes:.3f}")


if __name__ == "__main__":
    main()
