"""Calibrating a held-out listener's subject layer: optimisation and regularisation arms.

Setting (as in experiments/subject_layer_fbcspnet/stage4_calibrate.py): a base network (shared spatial filters,
shared head, one low-rank subject layer per training listener) was trained on 16 listeners; listeners 2, 7, 12 and
17 were never seen. A held-out listener's own layer (gain, U, V; 4,224 parameters, starting at the identity) is
fitted on n labelled windows per song from the earlier part of their recordings, with everything else frozen, and
tested on their last 20% (after a gap). Labelled windows are split 80/20 per song into fit and early-stopping
windows, with the pilot's seeds (draw d of size n of listener h: seed 1000 h + 10 n + d), so the windows are the
pilot's. Validation (early stopping) loss uses full windows without dropout, checked every 10 steps, patience 8
checks, best state restored. Test windows are only used to report accuracy; nothing is chosen on them.

Arms (per labelled-window set):
  control          the pilot's recipe: AdamW lr 3e-3, weight decay 1e-4, at most 600 steps
  lr 3e-3 ... 0.1  the same with a step budget of 3000 and learning rates 3e-3, 1e-2, 3e-2, 1e-1. The pilot's
                   cap bound in most of its cells, so this separates "under-optimised" from "needs more data"
  tuned lr         the learning rate of the scan arm with the lowest early-stopping loss (lr*): the accuracy of
                   that arm (a rule that uses only the labelled windows)
  at lr*, one regulariser each, then all three together ("regularised"):
  + wd             AdamW weight decay 0.1 on gain, U, V (decoupled: pulls the layer toward the identity)
  + dropout        p = 0.2 on the 108 standardised log-variance features while fitting
  + crops          random sub-windows of 0.6, 0.8 or 1.0 s taken inside each chosen window while fitting
  + all            all three
  ensemble x5      (--ensemble) 5 copies of '+ all', each with a different 80/20 re-split of the same labelled
                   windows; probabilities averaged

Revision note: the first version of this file scanned weight decay in {1, 10} at lr 3e-3 and ran the arms at a
3000-step cap. A single timing cell (listener 12, 10 per song, draw 0) showed that those decays collapsed the layer
to the identity, that crops stopped early, and that even 3000 steps at lr 3e-3 was still improving. The learning-rate
scan and the gentler decay above replace that design; the other cells were never run with it.

The subject layer and the spatial filters are merged into one filter bank per step (A = diag(1 + gain) + U V^T is
the same for every window of a single subject), which is what makes a step several times cheaper than the network's
per-window forward pass; check_helpers verifies that the result is the same as the network's.

Run (one process at a time), from the repository root:
  PYTHONPATH=$PWD/src nice -n 19 python experiments/calibration_regularised/calibrate_regularised.py --tag run1
Writes artifacts/calibration_<tag>.json next to this file; baselines.py fits FBCSP + SVM and LR on the same windows.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn.functional as F

SUBJECT_LAYER_DIR = Path(__file__).resolve().parents[1] / "subject_layer_fbcspnet"
sys.path.insert(0, str(SUBJECT_LAYER_DIR))
from common import BANDS, N_COMP, N_SONGS  # noqa: E402
from stage4_calibrate import calibration_net, pick  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.train import set_seed  # noqa: E402
from sandbox.train.subject_fbcsp import MIN_POWER, SubjectFBCSPNet  # noqa: E402

INPUTS = SUBJECT_LAYER_DIR / "artifacts"  # bands_k20.npy, meta_k20.npz and the base network's checkpoint
OUT = artifact_dir(__file__)
BASE_CKPT = "ckpt_k20_random-lowrank_heldout-2-7-12-17_seed0.pt"
HELD_OUT = [2, 7, 12, 17]
BATCH, EVAL_EVERY, PATIENCE = 64, 10, 8
CAP_PILOT, CAP = 600, 3000
LR_PILOT, LR_SCAN = 3e-3, (3e-3, 1e-2, 3e-2, 1e-1)
WD_PILOT, WD_REG, DROPOUT = 1e-4, 0.1, 0.2
CROP_SAMPLES = (75, 100, 125)  # 0.6, 0.8, 1.0 s at 125 Hz
N_ENSEMBLE = 5
REGULARISERS = {"+ wd": dict(wd=WD_REG), "+ dropout": dict(drop=DROPOUT), "+ crops": dict(crop=True), "+ all": dict(wd=WD_REG, drop=DROPOUT, crop=True)}


def logits_of(net, x, drop=0.0, training=False):
    """Logits of a one-subject network (shared head), computed with the subject layer folded into the filters."""
    layer = torch.diag(1 + net.gain[0]) + net.U[0] @ net.V[0].T  # (channels, channels)
    filters = net.spatial[0] @ layer  # (bands, components, channels)
    z = torch.einsum("kmc,bkct->bkmt", filters, x)
    f = (torch.log((z**2).mean(-1).clamp_min(MIN_POWER)).flatten(1) - net.mean[0]) / net.std[0]
    if drop:
        f = F.dropout(f, drop, training)
    return f @ net.weight[0].T + net.bias[0]


def random_crops(x, g):
    """One random length per batch, a random start per window, inside each window: (B, bands, ch, T) -> (B, bands, ch, L)."""
    length = int(CROP_SAMPLES[g.integers(len(CROP_SAMPLES))])
    starts = torch.as_tensor(g.integers(0, x.shape[-1] - length + 1, size=len(x)))
    idx = (starts[:, None] + torch.arange(length))[:, None, None, :].expand(-1, x.shape[1], x.shape[2], -1)
    return torch.gather(x, 3, idx)


def calibrate(base, k, Xt, yt, fit_idx, val_idx, cfg, seed):
    """Fit one held-out listener's layer. Returns (network, step of the best validation loss, that loss)."""
    set_seed(seed)
    g = np.random.default_rng(seed)
    net = calibration_net(base, k)
    for p in net.parameters():
        p.requires_grad_(False)
    params = [net.gain, net.U, net.V]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("wd", WD_PILOT))
    Xv, yv = Xt[torch.as_tensor(val_idx)], yt[torch.as_tensor(val_idx)]

    def val_loss():
        with torch.no_grad():
            return float(F.cross_entropy(logits_of(net, Xv), yv))

    snapshot = lambda: {n: v.clone() for n, v in net.state_dict().items()}  # noqa: E731
    best, best_state, best_step, bad, step = val_loss(), snapshot(), 0, 0, 0
    batch, order = min(BATCH, len(fit_idx)), []
    while step < cfg["cap"]:
        if len(order) < batch:
            order = list(g.permutation(fit_idx)) + order
        b, order = torch.as_tensor(np.array(order[-batch:])), order[:-batch]
        x = random_crops(Xt[b], g) if cfg.get("crop") else Xt[b]
        loss = F.cross_entropy(logits_of(net, x, cfg.get("drop", 0.0), True), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % EVAL_EVERY == 0:
            v = val_loss()
            if v < best - 1e-4:
                best, best_state, best_step, bad = v, snapshot(), step, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    net.load_state_dict(best_state)
    return net, best_step, best


def test_probs(net, Xt, test):
    with torch.no_grad():
        return F.softmax(logits_of(net, Xt[torch.as_tensor(test)]), 1)


def accuracy(probs, yt, test):
    return float((probs.argmax(1) == yt[torch.as_tensor(test)]).float().mean())


def resplit(labelled, y, g):
    """A different 80/20 split per song of the same labelled windows (indices)."""
    fit, val = [], []
    for c in range(N_SONGS):
        members = g.permutation(labelled[y[labelled] == c])
        n_val = max(1, int(round(0.2 * len(members))))
        val += list(members[:n_val])
        fit += list(members[n_val:])
    return np.array(fit), np.array(val)


def run_cell(base, k, Xt, yt, fit, val, labelled, test, seed, ensemble):
    """All arms for one set of labelled windows: {arm: test accuracy, 'steps: arm': step of best val loss, ...}."""
    row = {}

    def record(name, cfg, f=fit, v=val, s=seed):
        net, step, loss = calibrate(base, k, Xt, yt, f, v, cfg, s)
        probs = test_probs(net, Xt, test)
        row[name], row[f"steps: {name}"], row[f"val loss: {name}"] = accuracy(probs, yt, test), step, loss
        return probs

    record("control", dict(lr=LR_PILOT, cap=CAP_PILOT))
    for lr in LR_SCAN:
        record(f"lr {lr:g}", dict(lr=lr, cap=CAP))
    star = min(LR_SCAN, key=lambda lr: row[f"val loss: lr {lr:g}"])  # chosen on the early-stopping windows only
    row["lr*"] = star
    row["tuned lr"], row["steps: tuned lr"] = row[f"lr {star:g}"], row[f"steps: lr {star:g}"]
    for name, extra in REGULARISERS.items():
        record(name, dict(lr=star, cap=CAP, **extra))
    if ensemble:
        total = 0
        for m in range(N_ENSEMBLE):
            f, v = resplit(labelled, yt.numpy(), np.random.default_rng(seed + 7919 * (m + 1)))
            net, _, _ = calibrate(base, k, Xt, yt, f, v, dict(lr=star, cap=CAP, **REGULARISERS["+ all"]), seed + 31 * m)
            total = total + test_probs(net, Xt, test)
        row["ensemble x5"] = accuracy(total, yt, test)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="unique name of this run (the output file)")
    ap.add_argument("--heldout", type=int, nargs="+", default=HELD_OUT)
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40], help="labelled windows per song")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--ckpt", default=BASE_CKPT)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    mne.set_log_level("ERROR")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / f"calibration_{args.tag}.json"
    if out_file.exists():
        sys.exit(f"{out_file} exists: choose another --tag")

    X = np.load(INPUTS / "bands_k20.npy", mmap_mode="r")
    meta = np.load(INPUTS / "meta_k20.npz")
    y, tr, te, subj, listeners = meta["y"], meta["train"], meta["test"], meta["subj"], list(meta["listeners"])
    base = SubjectFBCSPNet(len(listeners), len(BANDS), X.shape[2], N_COMP, N_SONGS, subject_layer="lowrank")
    base.load_state_dict(torch.load(INPUTS / args.ckpt, weights_only=False)["best_state"])
    base.eval()

    rows = []
    for h in args.heldout:
        k = listeners.index(h)
        idx = np.flatnonzero(subj == k)
        Xl = np.asarray(X[idx]).astype(np.float32)  # this listener's windows in memory
        yl = y[idx].astype(np.int64)
        train_local, test_local = np.flatnonzero(tr[idx]), np.flatnonzero(te[idx])
        Xt, yt = torch.from_numpy(Xl), torch.from_numpy(yl)
        for n in args.sizes:
            for d in range(args.draws):
                seed = 1000 * h + 10 * n + d
                fit, val = pick(train_local, yl, n, np.random.default_rng(seed))
                labelled = np.concatenate([fit, val])
                row = dict(listener=h, size=n, draw=d, windows=len(labelled))
                row.update(run_cell(base, k, Xt, yt, fit, val, labelled, test_local, seed, args.ensemble))
                rows.append(row)
                out_file.write_text(json.dumps(rows))
                show = ["control", "lr 0.003", "lr 0.01", "lr 0.03", "lr 0.1", "tuned lr", *REGULARISERS] + (["ensemble x5"] if args.ensemble else [])
                print(f"listener {h}, {n} per song, draw {d} (lr* {row['lr*']:g}): " + ", ".join(f"{a} {row[a]:.3f}" for a in show) + f"  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
