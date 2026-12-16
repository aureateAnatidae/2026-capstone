"""Data, splits and the FBCSP building blocks shared by the stages of the subject-layer experiment.

Everything that is fitted from data (CSP filters, alignment whitening, classifier heads) uses the
training windows of the temporal split only: per recording, train = the first part, validation =
the 15% before the test part, test = the last 20%, with GAP windows between the parts.
"""

import numpy as np
from mne.decoding import CSP
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sandbox.preprocess.windows import GAP, band_windows, make_splits, recordings, song_labels, to_windows

BANDS = [(lo, lo + 4) for lo in range(4, 40, 4)]  # the standard filter bank, 4-40 Hz
N_COMP, REG = 12, 0.05
N_SONGS = 12
LR_GRID = (0.01, 0.1, 1.0, 10.0)


def temporal_masks(y):
    """Train / validation / test masks of the temporal split (same rule as sandbox.preprocess.windows)."""
    train, val, test = (np.zeros(len(y), bool) for _ in range(3))
    for c in np.unique(y):
        rec = np.flatnonzero(y == c)
        k = len(rec)
        n_test, n_val = int(round(0.20 * k)), int(round(0.15 * k))
        test[rec[k - n_test :]] = True
        val[rec[k - n_test - GAP - n_val : k - n_test - GAP]] = True
        train[rec[: k - n_test - GAP - n_val - GAP]] = True
    return train, val, test


def alignment_matrix(cov, shrink=0.05):
    """Euclidean-alignment whitening C^(-1/2) of a (channels, channels) covariance, shrunk toward the identity."""
    n = len(cov)
    reg = (1 - shrink) * cov + shrink * np.trace(cov) / n * np.eye(n)
    w, v = np.linalg.eigh(reg)
    return (v * w**-0.5) @ v.T


def listener_data(i, with_bands=True, dtype=np.float32):
    """One listener's labels, temporal masks, training covariance (broadband) and band-passed windows (n, bands, ch, samples)."""
    recs = recordings(i)
    y = song_labels(recs)
    train, val, test = temporal_masks(y)
    ref_train, ref_test = make_splits(y)["temporal blocks"]
    assert np.array_equal(train, ref_train) and np.array_equal(test, ref_test)
    broad = np.concatenate([to_windows(r) for r in recs]).astype(np.float64)[train]  # (n_train, ch, samples)
    cov = np.einsum("nct,ndt->cd", broad, broad) / (broad.shape[0] * broad.shape[2])
    out = dict(listener=i, y=y, train=train, val=val, test=test, cov=cov)
    if with_bands:
        out["bands"] = np.stack([band_windows(recs, lo, hi).astype(dtype) for lo, hi in BANDS], axis=1)
    return out


def fit_csp(X, y, n_comp=N_COMP):
    return CSP(n_components=n_comp, reg=REG, log=True).fit(X.astype(np.float64), y)


def csp_features(csps, band_windows_list):
    """(n, bands * N_COMP) log variances; band_windows_list[b] is (n, ch, samples)."""
    return np.concatenate([np.nan_to_num(c.transform(W.astype(np.float64)), neginf=-50, posinf=50) for c, W in zip(csps, band_windows_list)], axis=1)


def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def select_lr(F, y, train, val):
    """Logistic regression with C chosen on the validation windows; returns (model, C)."""
    best = max(LR_GRID, key=lambda C: make_lr(C).fit(F[train], y[train]).score(F[val], y[val]))
    return make_lr(best).fit(F[train], y[train]), best


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
