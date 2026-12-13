"""1 s windows, band-power features and leak-free splits of the 12-song, 125 Hz recordings.

Shared by the experiments that classify songs from windows (per_listener_12way, pooled_two_stage).
Recordings come from the 125 Hz music cache (`python -m sandbox.preprocess.music_cache`).
"""

import numpy as np
from sklearn.model_selection import train_test_split

from .music_cache import FS, SONGS, TRIM_END_S, TRIM_START_S, bandpass, load_song

WIN = int(FS)  # 1 s
GAP = 2  # windows left out between the training and the test part of a recording
BANDS = [(1, 4)] + [(lo, lo + 4) for lo in range(4, 60, 4)]  # band-power bands, Hz
EPS = 1e-8
SEED = 42
SPLITS = ["random 70/30", "random, temporal sizes", "temporal blocks"]


def recordings(listener: int) -> list[np.ndarray]:
    """The listener's 12 recordings with the first 5 s and last 2 s dropped: list of (channels, samples)."""
    start, end = round(TRIM_START_S * FS), round(TRIM_END_S * FS)
    return [load_song(num, [listener])[0][:, start:-end] for num in SONGS]


def to_windows(x: np.ndarray) -> np.ndarray:
    """(channels, samples) -> (windows, channels, WIN), consecutive and non-overlapping."""
    n = x.shape[1] // WIN
    return x[:, : n * WIN].reshape(x.shape[0], n, WIN).transpose(1, 0, 2)


def song_labels(recs: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.full(r.shape[1] // WIN, c) for c, r in enumerate(recs)])


def band_windows(recs: list[np.ndarray], lo: float, hi: float) -> np.ndarray:
    """Windows of all recordings band-passed to lo-hi Hz: (windows, channels, WIN)."""
    return np.concatenate([to_windows(bandpass(r.astype(np.float64), lo, hi, fs=FS)) for r in recs])


def log_power(windows: np.ndarray) -> np.ndarray:
    """Log mean square of each channel in each window: (windows, channels)."""
    return np.log(np.mean(windows**2, axis=2) + EPS)


def band_power_features(recs: list[np.ndarray]) -> np.ndarray:
    """Log band power of every channel in every band of BANDS: (windows, channels * bands)."""
    return np.concatenate([log_power(band_windows(recs, lo, hi)) for lo, hi in BANDS], axis=1)


def _temporal_masks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation / test masks of the temporal split: per recording, test = last 20%,
    validation = the 15% before it, train = what precedes, with GAP windows between each part."""
    train, val, test = (np.zeros(len(y), bool) for _ in range(3))
    for c in np.unique(y):
        rec = np.where(y == c)[0]
        k = len(rec)
        n_test, n_val = int(round(0.20 * k)), int(round(0.15 * k))
        test[rec[k - n_test :]] = True
        val[rec[k - n_test - GAP - n_val : k - n_test - GAP]] = True
        train[rec[: k - n_test - GAP - n_val - GAP]] = True
    return train, val, test


def temporal_validation_mask(y: np.ndarray) -> np.ndarray:
    """The validation windows of the temporal split (for early stopping without leakage):
    after the training part and before the test part, separated from both by GAP windows."""
    return _temporal_masks(y)[1]


def make_splits(y: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train/test masks over one listener's windows (labels y = song), for each split in SPLITS.

    random 70/30            stratified random split (the GuessTheMusic paper's protocol);
    random, temporal sizes  random split with as many training/test windows as the temporal one;
    temporal blocks         train on the first part of each recording, test on its last 20% after a
                            gap (a validation-sized hole of 15% and a second gap are also left out).
    """
    n, idx = len(y), np.arange(len(y))
    train, _, test = _temporal_masks(y)

    def mask(ids):
        m = np.zeros(n, bool)
        m[ids] = True
        return m

    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
    paper = (mask(tr), mask(te))
    tr, te = train_test_split(idx, train_size=int(train.sum()), test_size=int(test.sum()), stratify=y, random_state=SEED)
    return {SPLITS[0]: paper, SPLITS[1]: (mask(tr), mask(te)), SPLITS[2]: (train, test)}
