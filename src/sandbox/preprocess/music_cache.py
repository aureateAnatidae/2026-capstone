"""Continuous, normalised recordings of all 12 songs for all 20 listeners, for analyses that
work on whole recordings (events, correlations between listeners) and not on training windows.

Built with the main pipeline's `preprocess()` (same ICA eye-artefact removal, 0.1-60 Hz band-pass,
50 Hz notch, 10 s lead-in cropped, microvolts), then normalised per listener and channel over
the 12 recordings (channels that are flat are zeroed, values clipped at +-CLIP). Stored at the
pipeline's 125 Hz next to this file in artifacts/music_cache/ (about 1.6 GB), one file per
listener with an array (channels, samples) per song, starting at the song onset.

Build (once, about 15 minutes):  uv run python -m sandbox.preprocess.music_cache
"""

import json
import logging
import time

import mne
import numpy as np
import scipy.signal as sg

from sandbox.paths import artifact_dir
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess

logger = logging.getLogger(__name__)

N_SUBJECTS = 20
SONGS = list(range(1, 13))
FS = 125.0  # sampling rate of the main pipeline's preprocessed recordings (LoadMUSIN_G's default)
DEAD_STD_UV, CLIP = 1e-3, 10.0
TRIM_START_S, TRIM_END_S = 5, 2  # edges excluded from analyses (onset response, filter edge)
CACHE_DIR = artifact_dir(__file__, "music_cache")


def subject_file(i: int):
    return CACHE_DIR / f"sub-{i:03d}.npz"


def available_subjects() -> list[int]:
    return [i for i in range(1, N_SUBJECTS + 1) if subject_file(i).exists()]


def build_subject(i: int) -> None:
    df = LoadMUSIN_G(subject_slice=slice(i - 1, i), sessions=SONGS)
    assert len(df) == len(SONGS), f"subject {i}: {len(df)} recordings"
    preprocess(df, plot=False)
    raws = list(df["raw"])
    assert all(r.info["sfreq"] == FS for r in raws), "the pipeline no longer produces 125 Hz recordings"
    assert all(r.ch_names == raws[0].ch_names for r in raws)
    pooled = np.concatenate([r.get_data() for r in raws], axis=1)
    mean, std = pooled.mean(axis=1), pooled.std(axis=1)
    dead = std < DEAD_STD_UV
    std = np.where(dead, 1.0, std)
    out = {}
    for raw, num in zip(raws, df["song_num"]):
        x = (raw.get_data() - mean[:, None]) / std[:, None]
        x[dead] = 0.0
        out[f"song{int(num):02d}"] = np.clip(x, -CLIP, CLIP).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(subject_file(i), **out, dead=np.array(raws[0].ch_names)[dead])


def build_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    failures = {}
    for i in range(1, N_SUBJECTS + 1):
        if subject_file(i).exists():
            logger.info("subject %d: cached", i)
            continue
        t = time.time()
        try:
            build_subject(i)
            logger.info("subject %d: built in %.0f s", i, time.time() - t)
        except Exception as e:  # report, never drop silently
            failures[i] = f"{type(e).__name__}: {e}"
            logger.error("subject %d FAILED: %s", i, failures[i])
    if failures:
        (CACHE_DIR / "failures.json").write_text(json.dumps(failures, indent=1))


def load_song(num: int, subjects: list[int] | None = None) -> np.ndarray:
    """(listeners, channels, samples) of one song, cut to the shortest listener."""
    xs = []
    for i in subjects or available_subjects():
        with np.load(subject_file(i), allow_pickle=False) as f:
            xs.append(f[f"song{num:02d}"])
    t = min(x.shape[1] for x in xs)
    return np.stack([x[:, :t] for x in xs]).astype(np.float64)


def bandpass(x: np.ndarray, lo: float, hi: float, fs: float = FS) -> np.ndarray:
    """Zero-phase band-pass along the last axis (fs defaults to the cache's sampling rate, FS)."""
    return sg.sosfiltfilt(sg.butter(4, [lo, hi], "band", fs=fs, output="sos"), x, axis=-1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("ERROR")
    build_cache()
