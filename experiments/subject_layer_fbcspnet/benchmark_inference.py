"""How long does it take to classify windows with a fitted CSP versus SubjectFBCSPNet?

Listener 1. Times, per 1,000 windows and on one thread: the band-pass step both need (filtering the
recording into the 9 bands), applying 9 fitted CSPs, and the forward pass of the network with no, a
low-rank and a full subject layer (random weights: the cost does not depend on the values).
Needs artifacts/csp_per-listener_s01_split-temporal.joblib from stage1_baselines.py.

Run:  python experiments/subject_layer_fbcspnet/benchmark_inference.py
"""

import sys
import time
from pathlib import Path

import joblib
import mne
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS, csp_features, listener_data  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.preprocess.windows import band_windows, recordings  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

torch.set_num_threads(1)
mne.set_log_level("ERROR")
ARTIFACTS = artifact_dir(__file__)


def seconds(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


recs = recordings(1)
n = sum(r.shape[1] // 125 for r in recs)
t_band = seconds(lambda: [band_windows(recs, lo, hi) for lo, hi in BANDS], repeats=1)
d = listener_data(1)
B = d["bands"][:1000]  # (1000, 9, 128, 125) float32
csps = joblib.load(ARTIFACTS / "csp_per-listener_s01_split-temporal.joblib")
t_csp = seconds(lambda: csp_features(csps, [B[:, b] for b in range(len(BANDS))]))
X = torch.as_tensor(B)
subject = torch.zeros(len(X), dtype=torch.long)
print(f"{n} windows of listener 1; times per 1,000 windows, one thread")
print(f"band-pass into 9 bands (both models need it): {1000 * t_band / n:.2f} s")
print(f"apply 9 fitted CSPs (float64, includes the conversion):   {t_csp:.2f} s")
for name, kw in {"no subject layer": {}, "low-rank subject layer": dict(subject_layer="lowrank"), "full subject layer": dict(subject_layer="full")}.items():
    net = SubjectFBCSPNet(1, len(BANDS), B.shape[2], N_COMP, N_SONGS, **kw).eval()

    def run():
        with torch.no_grad():
            for s in range(0, len(X), 250):
                net(X[s : s + 250], subject[s : s + 250])

    print(f"network forward, {name:<24}: {seconds(run):.2f} s")
