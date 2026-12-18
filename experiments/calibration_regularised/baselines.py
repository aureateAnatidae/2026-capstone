"""Per-listener FBCSP + SVM and band-power LR fitted from scratch on the same labelled windows as the calibration arms.

For every held-out listener, size and draw of calibrate_regularised.py (same seeds, so the same windows), fit on the
n labelled windows per song (fit and early-stopping windows together: these baselines have no early stopping) and
score on the listener's last 20% after a gap. "Identification -> FBCSP" for a listener who was not in the base
network's training reduces to exactly this: the listener is known from the calibration windows, and their own FBCSP
+ SVM is fitted on them.

Run (cells are fitted in parallel):
  PYTHONPATH=$PWD/src nice -n 19 python experiments/calibration_regularised/baselines.py --tag run1 --jobs 4
Writes artifacts/baselines_<tag>.json next to this file.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
from joblib import Parallel, delayed

SUBJECT_LAYER_DIR = Path(__file__).resolve().parents[1] / "subject_layer_fbcspnet"
sys.path.insert(0, str(SUBJECT_LAYER_DIR))
from stage4_calibrate import fbcsp_baseline, lr_baseline, pick  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402

INPUTS = SUBJECT_LAYER_DIR / "artifacts"
OUT = artifact_dir(__file__)
HELD_OUT = [2, 7, 12, 17]


def one_cell(h, n, d, k, idx, y, tr, te):
    X = np.load(INPUTS / "bands_k20.npy", mmap_mode="r")
    Xl = np.asarray(X[idx]).astype(np.float32)
    yl = y[idx].astype(np.int64)
    train_local, test_local = np.flatnonzero(tr[idx]), np.flatnonzero(te[idx])
    fit, val = pick(train_local, yl, n, np.random.default_rng(1000 * h + 10 * n + d))
    labelled = np.concatenate([fit, val])
    return dict(listener=h, size=n, draw=d, windows=len(labelled), **{"band-power LR": lr_baseline(Xl, yl, labelled, test_local), "FBCSP + SVM": fbcsp_baseline(Xl, yl, labelled, test_local)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--heldout", type=int, nargs="+", default=HELD_OUT)
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / f"baselines_{args.tag}.json"
    if out_file.exists():
        sys.exit(f"{out_file} exists: choose another --tag")
    meta = np.load(INPUTS / "meta_k20.npz")
    y, tr, te, subj, listeners = meta["y"], meta["train"], meta["test"], meta["subj"], list(meta["listeners"])
    t0 = time.time()
    cells = [(h, n, d) for h in args.heldout for n in args.sizes for d in range(args.draws)]
    rows = Parallel(n_jobs=args.jobs)(
        delayed(one_cell)(h, n, d, listeners.index(h), np.flatnonzero(subj == listeners.index(h)), y, tr, te) for h, n, d in cells
    )
    out_file.write_text(json.dumps(rows))
    for r in rows:
        print(f"listener {r['listener']}, {r['size']} per song, draw {r['draw']}: FBCSP + SVM {r['FBCSP + SVM']:.3f}, band-power LR {r['band-power LR']:.3f}")
    print(f"{len(rows)} cells in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
