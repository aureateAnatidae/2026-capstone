"""Stage 3: one network with a subject layer, trained from random initialisation on many listeners.

Stage 2 (4 listeners) found that a trainable subject layer is what matters and that the CSP initialisation
does not help, so only random-initialised arms are run here (no CSP fits). One arm per process; the data are
read from the memory-mapped array of scale_data.py. Temporal split: train = first part of each recording,
validation = the block before the test part, test = its last 20% after a gap. Accuracy is reported per
listener (12-way, chance 1/12) and compared with the per-listener FBCSP + SVM of the earlier 20-listener run.

Run:  python experiments/subject_layer_fbcspnet/stage3_scale.py --arm random-lowrank --seed 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.train import set_seed  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
LAYERS = {"random-none": None, "random-lowrank": "lowrank", "random-full": "full"}


def tensor(X, idx):
    """Windows idx (sorted, for read locality) of the memory-mapped array as a float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(X[idx]).astype(np.float32))


@torch.no_grad()
def predict(net, X, idx, subj, size=256):
    net.eval()
    return torch.cat([net(tensor(X, idx[s : s + size]), subj[idx[s : s + size]]) for s in range(0, len(idx), size)])


def per_listener(net, X, idx, y, subj):
    ok = predict(net, X, idx, subj).argmax(1).numpy() == y[idx]
    s = subj[idx].numpy()
    return [float(ok[s == k].mean()) for k in range(int(subj.max()) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(LAYERS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=20, help="number of listeners in the prepared data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()

    X = np.load(ARTIFACTS / f"bands_k{args.k}.npy", mmap_mode="r")
    meta = np.load(ARTIFACTS / f"meta_k{args.k}.npz")
    y, tr, va, te = meta["y"], meta["train"], meta["val"], meta["test"]
    subj = torch.as_tensor(meta["subj"])
    K = len(meta["listeners"])
    tri, vai, tei = np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(te)
    yt = torch.as_tensor(y)
    print(f"{args.arm} seed {args.seed}: {K} listeners, train {len(tri)}, validation {len(vai)}, test {len(tei)}", flush=True)

    set_seed(args.seed)
    net = SubjectFBCSPNet(K, len(BANDS), X.shape[2], N_COMP, N_SONGS, subject_layer=LAYERS[args.arm])
    # standardiser of the random features, from a sample of training windows (the head stays random)
    sample = np.sort(np.random.default_rng(args.seed).choice(tri, 3000, replace=False))
    with torch.no_grad():
        net.eval()
        F = net.features(tensor(X, sample), subj[sample])
    net.mean.copy_(F.mean(0, keepdim=True))
    net.std.copy_(F.std(0, keepdim=True) + 1e-8)

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)

    def val_loss():
        return float(torch.nn.functional.cross_entropy(predict(net, X, vai, subj), yt[vai]))

    best, best_state, bad, history = val_loss(), {k: v.clone() for k, v in net.state_dict().items()}, 0, []
    for ep in range(args.epochs):
        net.train()
        for b in np.array_split(rng.permutation(tri), len(tri) // args.batch):
            b = np.sort(b)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(tensor(X, b), subj[b]), yt[b])
            loss.backward()
            opt.step()
        v = val_loss()
        history.append(v)
        print(f"epoch {ep + 1:>3} validation loss {v:.3f}  [{time.time() - t0:.0f} s]", flush=True)
        if v < best - 1e-4:
            best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    test, val = per_listener(net, X, tei, y, subj), per_listener(net, X, vai, y, subj)
    print(f"{args.arm} seed {args.seed}: test {np.mean(test):.3f} (validation {np.mean(val):.3f}, {len(history)} epochs, best epoch {int(np.argmin(history)) + 1})", flush=True)
    print(np.round(test, 2).tolist(), flush=True)
    (ARTIFACTS / f"stage3_k{K}_{args.arm}_seed{args.seed}.json").write_text(json.dumps(dict(test=test, val=val, epochs=len(history), history=history)))


if __name__ == "__main__":
    main()
