"""Stage 5: which bands and electrodes does the subject-layer network use, and does calibration change that?

For a held-out listener h (never seen by the 16-listener base network of stage 3 --exclude), five versions of
the network are scored on the listener's temporal-split test windows:
  zero-shot       the base network with the listener's layer at the identity (accuracy at chance);
  calibrated-10   the layer calibrated on 10 labelled windows per song (stage4_calibrate.calibrate, same subsets
                  and seeds as stage 4: draw 0), shared weights frozen;
  calibrated-40   the same with 40 windows per song;
  calibrated-all  the same with all of the listener's training windows;
  joint           the 20-listener network of stage 3, trained with this listener (its own layer; the shared
                  weights differ from the base network, so this is a reference, not a 'before' of the calibration).

Permutation importance on the test windows (the signal of a band, or of an electrode, is replaced by that of a
random other test window of the same listener, which keeps its distribution and removes its information):
  bands:      all 128 electrodes of one band at a time, R_BANDS shuffles;
  electrodes: one electrode in all 9 bands at a time, R_ELEC shuffles.
Importance = increase of the cross-entropy loss on the true songs (and the drop in accuracy). The network's
dependence on a band or electrode is what is measured; it does not say that the brain signal there carries the music.

Also saved: the effective electrode weight of the spatial filters after the subject layer, W_k A_s, and how
much calibration changes each electrode (the column norm of A_s - I and the diagonal gain).

Run:  python experiments/subject_layer_fbcspnet/stage5_interpret.py --heldout 12
Writes results/interp_h<listener>.npz (small, tracked) and artifacts/calibrated_layers_h<listener>.pt.
"""

import argparse
import sys
import time
from pathlib import Path

import mne
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS  # noqa: E402
from stage4_calibrate import accuracy, calibrate, calibration_net, pick, tensor  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.train import set_seed  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
RESULTS = Path(__file__).parent / "results"
R_BANDS, R_ELEC = 20, 8
CALIBRATIONS = [("calibrated-10", 10), ("calibrated-40", 40), ("calibrated-all", 0)]


def load_model(ckpt, k, n_ch):
    net = SubjectFBCSPNet(k, len(BANDS), n_ch, N_COMP, N_SONGS, subject_layer="lowrank")
    net.load_state_dict(torch.load(ARTIFACTS / ckpt, weights_only=False)["best_state"])
    return net.eval()


@torch.no_grad()
def loss_acc(net, T, y):
    logits = net(T, torch.zeros(len(T), dtype=torch.long))
    return float(torch.nn.functional.cross_entropy(logits, y)), float((logits.argmax(1) == y).float().mean())


def importance(net, T, y, rng):
    """Permutation importance of each band and each electrode on the test windows T (n, bands, electrodes, samples)."""
    base_loss, base_acc = loss_acc(net, T, y)
    n = len(T)
    band_loss, band_acc = np.zeros((T.shape[1], R_BANDS)), np.zeros((T.shape[1], R_BANDS))
    for b in range(T.shape[1]):
        orig = T[:, b].clone()
        for r in range(R_BANDS):
            T[:, b] = orig[torch.as_tensor(rng.permutation(n))]
            loss, acc = loss_acc(net, T, y)
            band_loss[b, r], band_acc[b, r] = loss - base_loss, base_acc - acc
        T[:, b] = orig
    elec_loss, elec_acc = np.zeros((T.shape[2], R_ELEC)), np.zeros((T.shape[2], R_ELEC))
    for c in range(T.shape[2]):
        orig = T[:, :, c].clone()
        for r in range(R_ELEC):
            T[:, :, c] = orig[torch.as_tensor(rng.permutation(n))]
            loss, acc = loss_acc(net, T, y)
            elec_loss[c, r], elec_acc[c, r] = loss - base_loss, base_acc - acc
        T[:, :, c] = orig
    return dict(loss=base_loss, acc=base_acc, band_loss=band_loss, band_acc=band_acc, elec_loss=elec_loss, elec_acc=elec_acc)


def layer_summaries(net):
    """Effective electrode weights of the spatial filters after the subject layer, and the change the layer makes."""
    n_ch = net.spatial.shape[-1]
    with torch.no_grad():
        A = torch.eye(n_ch) + torch.diag(net.gain[0]) + net.U[0] @ net.V[0].T
        eff = torch.einsum("kmc,cd->kmd", net.spatial[0], A)  # (bands, comps, electrodes)
        return dict(
            eff_weight=eff.pow(2).sum(1).sqrt().numpy(),  # (bands, electrodes)
            layer_change=(A - torch.eye(n_ch)).norm(dim=0).numpy(),  # per electrode (column of A - I)
            gain=net.gain[0].numpy().copy(),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", type=int, required=True, help="one held-out listener number")
    ap.add_argument("--base", default="ckpt_k20_random-lowrank_heldout-2-7-12-17_seed0.pt")
    ap.add_argument("--joint", default="ckpt_k20_random-lowrank_seed0.pt")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    mne.set_log_level("ERROR")
    t0 = time.time()
    h = args.heldout

    X = np.load(ARTIFACTS / f"bands_k{args.k}.npy", mmap_mode="r")
    meta = np.load(ARTIFACTS / f"meta_k{args.k}.npz")
    y, tr, te, subj, listeners = meta["y"], meta["train"], meta["test"], meta["subj"], list(meta["listeners"])
    k = listeners.index(h)
    idx = np.flatnonzero(subj == k)
    train_h, test_h = idx[tr[idx]], np.sort(idx[te[idx]])
    base, joint = load_model(args.base, args.k, X.shape[2]), load_model(args.joint, args.k, X.shape[2])
    T = tensor(X, test_h)
    yt = torch.as_tensor(y[test_h])

    nets = {"zero-shot": calibration_net(base, k)}
    for name, n in CALIBRATIONS:
        set_seed(1000 * h + 10 * n)
        rng = np.random.default_rng(1000 * h + 10 * n)
        fit_idx, val_idx = pick(train_h, y, n, rng)
        net, steps = calibrate(base, k, X, y, fit_idx, val_idx, False, 0, "steps")
        nets[name] = net
        print(f"listener {h} {name}: {len(fit_idx) + len(val_idx)} labelled windows, best step {steps}, test accuracy {accuracy(net, X, y, test_h):.3f}  [{time.time() - t0:.0f} s]", flush=True)
    nets["joint"] = calibration_net(joint, k)
    torch.save({name: {p: getattr(net, p).detach().clone() for p in ("gain", "U", "V")} for name, net in nets.items()}, ARTIFACTS / f"calibrated_layers_h{h}.pt")

    out = {}
    for name, net in nets.items():
        res = importance(net.eval(), T, yt, np.random.default_rng(7 * h + len(name)))
        res.update(layer_summaries(net))
        for key, value in res.items():
            out[f"{name}__{key}"] = np.asarray(value)
        print(f"listener {h} {name}: test accuracy {res['acc']:.3f}, loss {res['loss']:.3f}; top band {int(res['band_loss'].mean(1).argmax())}, top electrode index {int(res['elec_loss'].mean(1).argmax())}  [{time.time() - t0:.0f} s]", flush=True)
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / f"interp_h{h}.npz", **out)
    print(f"saved results/interp_h{h}.npz", flush=True)


if __name__ == "__main__":
    main()
