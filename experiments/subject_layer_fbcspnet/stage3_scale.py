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
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.preprocess.windows import make_splits  # noqa: E402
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
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint of this arm/split/seed (--epochs is the total cap)")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="listener numbers held out of the training (and of the reported accuracy)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--split", choices=["temporal", "random"], default="temporal",
                    help="temporal: leak-free blocks; random: each listener's random 70/30 windows (leaky), validation = a random 20% of the training windows")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()

    X = np.load(ARTIFACTS / f"bands_k{args.k}.npy", mmap_mode="r")
    meta = np.load(ARTIFACTS / f"meta_k{args.k}.npz")
    y, tr, va, te = meta["y"], meta["train"], meta["val"], meta["test"]
    if args.split == "random":
        tr, va, te = (np.zeros(len(y), bool) for _ in range(3))
        for k in range(len(meta["listeners"])):
            idx = np.flatnonzero(meta["subj"] == k)  # this listener's windows, in recording order
            train, test = make_splits(y[idx])["random 70/30"]
            keep, val_idx = train_test_split(idx[train], test_size=0.2, stratify=y[idx[train]], random_state=42)
            tr[keep], va[val_idx], te[idx[test]] = True, True, True
    suffix = "" if args.split == "temporal" else f"_split-{args.split}"
    if args.exclude:  # held-out listeners: none of their windows is used for training, validation or testing
        gone = np.isin(meta["listeners"][meta["subj"]], args.exclude)
        tr, va, te = tr & ~gone, va & ~gone, te & ~gone
        suffix += "_heldout-" + "-".join(map(str, args.exclude))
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
    stem = f"k{K}_{args.arm}{suffix}_seed{args.seed}"
    ckpt_path, csv_path = ARTIFACTS / f"ckpt_{stem}.pt", ARTIFACTS / f"history_{stem}.csv"

    def val_metrics():
        logits = predict(net, X, vai, subj)
        return float(torch.nn.functional.cross_entropy(logits, yt[vai])), float((logits.argmax(1).numpy() == y[vai]).mean())

    log, bad, start = [], 0, 0  # one dict per epoch
    best, best_state = val_metrics()[0], {k: v.clone() for k, v in net.state_dict().items()}
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        best, best_state, bad, log = ck["best"], ck["best_state"], ck["bad"], ck["log"]
        rng.bit_generator.state = ck["rng"]
        start = len(log)
        print(f"resumed from {ckpt_path.name} at epoch {start} (best validation loss {best:.3f}, {bad} epochs without improvement)", flush=True)

    for ep in range(start, args.epochs):
        net.train()
        losses = []
        for b in np.array_split(rng.permutation(tri), len(tri) // args.batch):
            b = np.sort(b)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(tensor(X, b), subj[b]), yt[b])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        v, acc = val_metrics()
        improved = v < best - 1e-4
        if improved:
            best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
        log.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), val_loss=v, val_acc=acc))
        print(f"epoch {ep + 1:>3}  train loss {np.mean(losses):.3f}  validation loss {v:.3f}  validation accuracy {acc:.3f}{'  *' if improved else ''}  [{time.time() - t0:.0f} s]", flush=True)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), best=best, best_state=best_state, bad=bad, log=log, rng=rng.bit_generator.state), ckpt_path)
        csv_path.write_text("epoch,train_loss,val_loss,val_acc\n" + "".join(f"{r['epoch']},{r['train_loss']:.5f},{r['val_loss']:.5f},{r['val_acc']:.5f}\n" for r in log))
        if bad >= args.patience:
            print(f"stopped: no improvement of the validation loss for {args.patience} epochs", flush=True)
            break
    net.load_state_dict(best_state)
    history = [r["val_loss"] for r in log]
    test, val = per_listener(net, X, tei, y, subj), per_listener(net, X, vai, y, subj)
    print(f"{args.arm} seed {args.seed}: test {np.nanmean(test):.3f} (validation {np.nanmean(val):.3f}, {len(history)} epochs, best epoch {int(np.argmin(history)) + 1})", flush=True)
    print(np.round(test, 2).tolist(), flush=True)
    (ARTIFACTS / f"stage3_{stem}.json").write_text(json.dumps(dict(test=test, val=val, epochs=len(history), history=history, log=log)))


if __name__ == "__main__":
    main()
