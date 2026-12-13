"""Stage 4: calibrate a held-out listener on a network trained without them.

The base network (stage3_scale.py --exclude ...) never saw the held-out listeners: it has the shared spatial
filters and head and a low-rank subject layer for each training listener. A held-out listener's own layer is
still at the identity (zero-shot). Calibration fits only that listener's layer (gain, U, V: 4,224 parameters)
on n labelled windows per song from the earlier part of their recordings (the temporal split's training
part), with the rest frozen; the labelled windows are split 80/20 into fit windows and early-stopping
windows, so every labelled window counts toward the budget. The test windows are the listener's later
windows (the temporal split's test part), never used for fitting or for choosing anything. Calibration
settings (learning rate 3e-3, weight decay 1e-4, at most 60 epochs, patience 8) were fixed beforehand.

Baselines on the same labelled windows: zero-shot (no calibration), logistic regression on log band power
of the same windows, and per-listener FBCSP + SVM (a CSP per band, only for the sizes in --fbcsp-sizes).

Run:  python experiments/subject_layer_fbcspnet/stage4_calibrate.py --ckpt ckpt_k20_random-lowrank_heldout-2-7-12-17_seed0.pt --heldout 2 7 12 17
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS, csp_features, fit_csp, svm  # noqa: E402
from compare import FBCSP_SVM, LR_BAND  # noqa: E402  (per-listener references, listeners 1..20)

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.train import set_seed  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
LR_CAL, WD_CAL, EPOCHS_CAL, PATIENCE_CAL, BATCH_CAL = 3e-3, 1e-4, 60, 8, 64


def tensor(X, idx):
    return torch.from_numpy(np.ascontiguousarray(X[np.sort(idx)]).astype(np.float32))


def calibration_net(base, k):
    """A one-subject network with the shared parts of `base` and the layer of its subject k."""
    cal = SubjectFBCSPNet(1, len(BANDS), base.spatial.shape[-1], N_COMP, N_SONGS, subject_layer="lowrank")
    with torch.no_grad():
        for name in ("spatial", "mean", "std", "weight", "bias"):
            getattr(cal, name).copy_(getattr(base, name))
        for name in ("gain", "U", "V"):
            getattr(cal, name).copy_(getattr(base, name)[k : k + 1])
    return cal


def accuracy(net, X, y, idx):
    idx = np.sort(idx)
    net.eval()
    with torch.no_grad():
        pred = net(tensor(X, idx), torch.zeros(len(idx), dtype=torch.long)).argmax(1).numpy()
    return float(np.mean(pred == y[idx]))


def calibrate(base, k, X, y, fit_idx, val_idx, train_head, seed):
    cal = calibration_net(base, k)
    for p in cal.parameters():
        p.requires_grad_(False)
    params = [cal.gain, cal.U, cal.V] + ([cal.weight, cal.bias] if train_head else [])
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=LR_CAL, weight_decay=WD_CAL)
    yt = torch.as_tensor(y)
    zeros = lambda n: torch.zeros(n, dtype=torch.long)  # noqa: E731
    Xv = tensor(X, val_idx)
    yv = yt[np.sort(val_idx)]

    def val_loss():
        cal.eval()
        with torch.no_grad():
            return float(torch.nn.functional.cross_entropy(cal(Xv, zeros(len(yv))), yv))

    best, best_state, bad = val_loss(), {k_: v.clone() for k_, v in cal.state_dict().items()}, 0
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS_CAL):
        cal.train()
        for b in np.array_split(rng.permutation(fit_idx), max(1, len(fit_idx) // BATCH_CAL)):
            b = np.sort(b)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(cal(tensor(X, b), zeros(len(b))), yt[b])
            loss.backward()
            opt.step()
        v = val_loss()
        if v < best - 1e-4:
            best, best_state, bad = v, {k_: x.clone() for k_, x in cal.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE_CAL:
                break
    cal.load_state_dict(best_state)
    return cal


def pick(train_idx, y, n, rng):
    """n windows per song (all if n == 0) split 80/20 per song into fit and validation windows."""
    fit, val = [], []
    for c in range(N_SONGS):
        members = train_idx[y[train_idx] == c]
        chosen = rng.permutation(members)[: (n or len(members))]
        n_val = max(1, int(round(0.2 * len(chosen))))
        val += list(chosen[:n_val])
        fit += list(chosen[n_val:])
    return np.array(fit), np.array(val)


def band_power(X, idx):
    return np.log((tensor(X, idx).numpy() ** 2).mean(-1) + 1e-8).reshape(len(idx), -1)


def lr_baseline(X, y, labelled, test):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(band_power(X, labelled), y[np.sort(labelled)])
    return float(clf.score(band_power(X, test), y[np.sort(test)]))


def fbcsp_baseline(X, y, labelled, test):
    try:
        W, T = tensor(X, labelled).numpy(), tensor(X, test).numpy()
        csps = [fit_csp(W[:, b], y[np.sort(labelled)]) for b in range(len(BANDS))]
        sv = svm().fit(csp_features(csps, [W[:, b] for b in range(len(BANDS))]), y[np.sort(labelled)])
        return float(sv.score(csp_features(csps, [T[:, b] for b in range(len(BANDS))]), y[np.sort(test)]))
    except Exception as e:  # report, never drop silently
        print("FBCSP baseline failed:", type(e).__name__, e, flush=True)
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint file name in artifacts/ of the base network")
    ap.add_argument("--heldout", type=int, nargs="+", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40, 0], help="labelled windows per song; 0 = all training windows")
    ap.add_argument("--draws", type=int, default=3, help="random draws of the labelled windows per size (1 for size 0)")
    ap.add_argument("--fbcsp-sizes", type=int, nargs="*", default=[10, 40])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    mne.set_log_level("ERROR")
    t0 = time.time()

    X = np.load(ARTIFACTS / f"bands_k{args.k}.npy", mmap_mode="r")
    meta = np.load(ARTIFACTS / f"meta_k{args.k}.npz")
    y, tr, te, subj, listeners = meta["y"], meta["train"], meta["test"], meta["subj"], list(meta["listeners"])
    base = SubjectFBCSPNet(args.k, len(BANDS), X.shape[2], N_COMP, N_SONGS, subject_layer="lowrank")
    base.load_state_dict(torch.load(ARTIFACTS / args.ckpt, weights_only=False)["best_state"])
    base.eval()

    rows = []
    for h in args.heldout:
        k = listeners.index(h)
        idx = np.flatnonzero(subj == k)
        train_h, test_h = idx[tr[idx]], idx[te[idx]]
        zero = accuracy(calibration_net(base, k), X, y, test_h)
        print(f"listener {h}: zero-shot {zero:.3f} ({len(train_h)} labelled windows available, {len(test_h)} test windows)  [{time.time() - t0:.0f} s]", flush=True)
        rows.append(dict(listener=h, size=-1, draw=0, layer=zero))
        for n in args.sizes:
            for d in range(1 if n == 0 else args.draws):
                set_seed(1000 * h + 10 * n + d)
                rng = np.random.default_rng(1000 * h + 10 * n + d)
                fit_idx, val_idx = pick(train_h, y, n, rng)
                labelled = np.concatenate([fit_idx, val_idx])
                row = dict(listener=h, size=n, draw=d, windows=len(labelled))
                row["layer"] = accuracy(calibrate(base, k, X, y, fit_idx, val_idx, False, d), X, y, test_h)
                row["layer+head"] = accuracy(calibrate(base, k, X, y, fit_idx, val_idx, True, d), X, y, test_h)
                row["band-power LR"] = lr_baseline(X, y, labelled, test_h)
                if n in args.fbcsp_sizes and d == 0:
                    row["FBCSP + SVM"] = fbcsp_baseline(X, y, labelled, test_h)
                rows.append(row)
                print(f"listener {h}, {n or 'all'} per song (draw {d}, {len(labelled)} windows): " + ", ".join(f"{k_} {v:.3f}" for k_, v in row.items() if isinstance(v, float)) + f"  [{time.time() - t0:.0f} s]", flush=True)
        (ARTIFACTS / f"stage4_{Path(args.ckpt).stem}.json").write_text(json.dumps(rows))

    # summary: mean over listeners (and draws) per size
    names = ["layer", "layer+head", "band-power LR", "FBCSP + SVM"]
    ref = [l - 1 for l in args.heldout]
    print(f"\nheld-out listeners {args.heldout}; zero-shot (identity layer) {np.mean([r['layer'] for r in rows if r['size'] == -1]):.3f}")
    print(f"references with these listeners in training: per-listener FBCSP + SVM {np.mean([FBCSP_SVM[i] for i in ref]):.3f}, per-listener LR on band power {np.mean([LR_BAND[i] for i in ref]):.3f}")
    print(f"{'labelled per song':<18}" + "".join(f"{n:>15}" for n in names))
    for n in args.sizes:
        sel = [r for r in rows if r["size"] == n]
        cells = []
        for name in names:
            per_listener = [np.nanmean([r[name] for r in sel if r["listener"] == h and name in r] or [np.nan]) for h in args.heldout]
            cells.append(f"{np.nanmean(per_listener):>15.3f}" if not np.all(np.isnan(per_listener)) else f"{'-':>15}")
        print(f"{n or 'all':<18}" + "".join(cells))


if __name__ == "__main__":
    main()
