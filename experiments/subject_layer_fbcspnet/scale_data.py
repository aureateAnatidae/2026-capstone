"""Prepare the band-passed windows of many listeners as one memory-mapped float16 array.

20 listeners x 1345 windows x 9 bands x 128 channels x 125 samples is 7.7 GB in float16 (15.5 GB in
float32), which does not fit twice in memory; stage3_scale.py reads it with mmap instead. Also writes
the labels, listener index, temporal-split masks and training covariances.

Run:  python experiments/subject_layer_fbcspnet/scale_data.py [--listeners 1 2 ... 20]
Writes artifacts/bands_k<K>.npy and artifacts/meta_k<K>.npz.
"""

import argparse
import sys
import time
from pathlib import Path

import mne
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, listener_data  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.preprocess.windows import WIN, recordings  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
N_CHANNELS = 128


def n_windows(i):
    return sum(r.shape[1] // WIN for r in recordings(i))


def fill(i, start, n, path):
    mne.set_log_level("ERROR")
    d = listener_data(i)
    assert len(d["y"]) == n
    X = np.load(path, mmap_mode="r+")
    X[start : start + n] = d["bands"].astype(np.float16)
    X.flush()
    return {k: d[k] for k in ("y", "train", "val", "test", "cov")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listeners", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    L = args.listeners
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    counts = Parallel(n_jobs=args.jobs)(delayed(n_windows)(i) for i in L)
    starts = np.concatenate([[0], np.cumsum(counts)])
    path = ARTIFACTS / f"bands_k{len(L)}.npy"
    X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(int(starts[-1]), len(BANDS), N_CHANNELS, WIN))
    del X
    print(f"{len(L)} listeners, {starts[-1]} windows, {path.stat().st_size / 1e9:.1f} GB on disk; counts in {time.time() - t0:.0f} s", flush=True)
    metas = Parallel(n_jobs=args.jobs)(delayed(fill)(i, int(starts[k]), counts[k], path) for k, i in enumerate(L))
    np.savez(
        ARTIFACTS / f"meta_k{len(L)}.npz",
        listeners=np.array(L),
        y=np.concatenate([m["y"] for m in metas]),
        subj=np.concatenate([np.full(len(m["y"]), k) for k, m in enumerate(metas)]),
        train=np.concatenate([m["train"] for m in metas]),
        val=np.concatenate([m["val"] for m in metas]),
        test=np.concatenate([m["test"] for m in metas]),
        cov=np.stack([m["cov"] for m in metas]),
    )
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
