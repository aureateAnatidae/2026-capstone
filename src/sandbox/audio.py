"""Audio-derived events shared by analyses of the music itself."""

import numpy as np
import scipy.signal as sg
import soundfile as sf

from sandbox.config import DATA_PATH

STEMS_DIR = DATA_PATH / "ds003774_Beats"  # drum-only stems; songs 4, 7 and 8 have none
DRUM_SONGS = [1, 2, 3, 5, 6, 9, 10, 11, 12]


def drum_onsets(num: int, min_gap_s=0.35, k_mad=3.0, lf_max_hz=300.0, max_gap_s=4.0):
    """Prominent drum onsets of song `num`: (times in s, strength, gap before in s).

    Onset = peak of the low-frequency (kick and snare body) spectral flux of the drum stem,
    at least `min_gap_s` apart and above median + k_mad * MAD; strength = the flux at the peak.
    """
    x, fs = sf.read(STEMS_DIR / f"{num}_beat.esh.wav")
    x = x.mean(axis=1) if x.ndim > 1 else x
    if fs != 8000:
        x, fs = sg.resample_poly(x, 8000, int(fs)), 8000
    f, t, s = sg.spectrogram(x, fs, nperseg=256, noverlap=192, mode="magnitude")
    d = np.maximum(0, np.diff(np.log1p(100 * s / s.max()), axis=1))
    flux = sg.savgol_filter(d[f < lf_max_hz].sum(axis=0), 5, 2)
    t = t[1:]
    med = np.median(flux)
    mad = 1.4826 * np.median(np.abs(flux - med))
    pk, _ = sg.find_peaks(flux, height=med + k_mad * mad, distance=int(min_gap_s / (t[1] - t[0])))
    times = t[pk]
    gap = np.minimum(np.r_[max_gap_s, np.diff(times)], max_gap_s)
    return times, flux[pk], gap
