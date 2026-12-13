"""Stage 1: does a pooled FBCSP recover per-listener accuracy with an alignment layer in front?

Temporal split only (train = first part of each recording, test = its last 20% after a gap). 12-way
song identification from 1 s windows at 125 Hz, K listeners pooled, listener known to the models that use it.
Arms (heads: logistic regression, C chosen on the validation windows, and an RBF SVM):
  pooled          one CSP per band fitted on all listeners' training windows, one head
  pooled+align    the same after each listener's windows are whitened with that listener's own
                  training covariance (Euclidean alignment, the cheapest 'subject layer')
  per-listener    a CSP per band and a head per listener (the 76.3% baseline of the 20-listener runs)
Everything fitted uses training windows only.

Run:  python experiments/subject_layer_fbcspnet/stage1_baselines.py --listeners 1 2 3 4
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import mne
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, alignment_matrix, csp_features, fit_csp, listener_data, select_lr, svm  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
CHANCE = 1 / 12


def per_listener_arm(i):
    mne.set_log_level("ERROR")
    d = listener_data(i)
    y, tr, va, te, B = d["y"], d["train"], d["val"], d["test"], d["bands"]
    csps = [fit_csp(B[tr, b], y[tr]) for b in range(len(BANDS))]
    F = csp_features(csps, [B[:, b] for b in range(len(BANDS))])
    lr, C = select_lr(F, y, tr, va)
    sv = svm().fit(F[tr], y[tr])
    joblib.dump(csps, ARTIFACTS / f"csp_per-listener_s{i:02d}_split-temporal.joblib")
    return dict(listener=i, lr=lr.score(F[te], y[te]), svm=sv.score(F[te], y[te]), C=C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listeners", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    L = args.listeners
    t0 = time.time()

    data = Parallel(n_jobs=min(len(L), args.jobs))(delayed(listener_data)(i) for i in L)
    y = np.concatenate([d["y"] for d in data])
    who = np.concatenate([np.full(len(d["y"]), d["listener"]) for d in data])
    tr, va, te = (np.concatenate([d[k] for d in data]) for k in ("train", "val", "test"))
    print(f"{len(L)} listeners, {len(y)} windows (train {tr.sum()}, validation {va.sum()}, test {te.sum()}); data in {time.time() - t0:.0f} s", flush=True)

    results = {}
    for name, align in (("pooled", False), ("pooled+align", True)):
        mats = {d["listener"]: alignment_matrix(d["cov"]) for d in data}
        csps, feats = [], []
        for b in range(len(BANDS)):
            Xb = np.concatenate([np.einsum("ij,njt->nit", mats[d["listener"]], d["bands"][:, b]) if align else d["bands"][:, b] for d in data])
            c = fit_csp(Xb[tr], y[tr])
            csps.append(c)
            feats.append(np.nan_to_num(c.transform(Xb.astype(np.float64)), neginf=-50, posinf=50))
            del Xb
        F = np.concatenate(feats, axis=1)
        lr, C = select_lr(F, y, tr, va)
        sv = svm().fit(F[tr], y[tr])
        joblib.dump(dict(csps=csps, align=mats if align else None), ARTIFACTS / f"csp_{name}_k{len(L)}_split-temporal.joblib")

        def per(model):
            return [float(np.mean(model.predict(F[te & (who == i)]) == y[te & (who == i)])) for i in L]

        results[name] = dict(lr=per(lr), svm=per(sv), C=C)
        print(f"{name:<13} LR (C={C}) {np.mean(results[name]['lr']):.3f} | SVM {np.mean(results[name]['svm']):.3f}   [{time.time() - t0:.0f} s]", flush=True)

    pl = Parallel(n_jobs=min(len(L), args.jobs))(delayed(per_listener_arm)(i) for i in L)
    results["per-listener"] = dict(lr=[r["lr"] for r in pl], svm=[r["svm"] for r in pl], C=[r["C"] for r in pl])
    print(f"per-listener  LR {np.mean(results['per-listener']['lr']):.3f} | SVM {np.mean(results['per-listener']['svm']):.3f}   [{time.time() - t0:.0f} s]", flush=True)

    print(f"\nTemporal split, chance {CHANCE:.3f}; mean test accuracy over {len(L)} listeners, then per listener {L}")
    for name, r in results.items():
        print(f"{name:<13} LR {np.mean(r['lr']):.3f} {np.round(r['lr'], 2).tolist()} | SVM {np.mean(r['svm']):.3f} {np.round(r['svm'], 2).tolist()}")
    (ARTIFACTS / f"stage1_k{len(L)}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
