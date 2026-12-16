"""Stage 2: SubjectFBCSPNet arms, initialised from the stage 1 CSP fits (temporal-split training windows only).

Each arm is a network (sandbox.train.subject_fbcsp) with a different subject layer, spatial layer and head,
initialised from fitted CSP filters and a logistic-regression head fitted on the network's own features of the
training windows. A 'frozen' arm is the initialisation itself and must match the corresponding stage 1
baseline; the '-ft' arms are then trained (AdamW, cross-entropy, early stopping on the validation windows,
whose weights are restored). Test windows are used only to report. Accuracy is the mean over listeners of the
per-listener test accuracy; chance 1/12.

Run:  python experiments/subject_layer_fbcspnet/stage2_network.py --listeners 1 2 3 4
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import mne
import numpy as np
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, N_COMP, N_SONGS, alignment_matrix, listener_data, select_lr  # noqa: E402

from sandbox.paths import artifact_dir  # noqa: E402
from sandbox.train import set_seed  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

ARTIFACTS = artifact_dir(__file__)
CHANCE = 1 / N_SONGS


def csp_filters(csps):
    return np.stack([c.filters_[:N_COMP] for c in csps])  # (bands, comp, channels)


@torch.no_grad()
def batched(fn, X, subj, size=256):
    return torch.cat([fn(X[s : s + size], subj[s : s + size]) for s in range(0, len(X), size)])


def per_listener_accuracy(net, X, y, subj, mask, n_listeners):
    net.eval()
    idx = np.flatnonzero(mask)
    pred = batched(net, X[idx], subj[idx]).argmax(1).numpy()
    ok = pred == y[idx]
    s = subj[idx].numpy()
    return [float(ok[s == k].mean()) for k in range(n_listeners)]


def fit_head(net, X, y, subj, tr, va, per_subject, random_head=False):
    """Standardiser and logistic-regression head fitted on the network's own features of the training windows."""
    net.eval()
    F = batched(net.features, X, subj).numpy()
    n_head = net.n_subjects if per_subject else 1
    mean, std, coef, intercept = [], [], [], []
    for h in range(n_head):
        sel = (subj.numpy() == h) if per_subject else np.ones(len(y), bool)
        scaler_mean, scaler_std = F[tr & sel].mean(0), F[tr & sel].std(0) + 1e-8
        if random_head:
            mean.append(scaler_mean)
            std.append(scaler_std)
            coef.append(net.weight[min(h, len(net.weight) - 1)].detach().numpy())
            intercept.append(net.bias[min(h, len(net.bias) - 1)].detach().numpy())
            continue
        lr, _ = select_lr(F, y, tr & sel, va & sel)
        sc, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
        full_coef = np.zeros((N_SONGS, F.shape[1]))
        full_int = np.full(N_SONGS, -1e3)
        full_coef[clf.classes_] = clf.coef_
        full_int[clf.classes_] = clf.intercept_
        mean.append(sc.mean_)
        std.append(sc.scale_)
        coef.append(full_coef)
        intercept.append(full_int)
    net.set_head(np.stack(mean), np.stack(std), np.stack(coef), np.stack(intercept))


def train(net, X, y, subj, tr, va, lr, epochs, patience=8, batch=128, wd=1e-4, seed=0):
    """AdamW + cross-entropy; the weights of the epoch with the lowest validation loss are restored."""
    set_seed(seed)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    tri, vai = np.flatnonzero(tr), np.flatnonzero(va)
    yt = torch.as_tensor(y)
    rng = np.random.default_rng(seed)

    def val_loss():
        net.eval()
        with torch.no_grad():
            return float(torch.nn.functional.cross_entropy(batched(net, X[vai], subj[vai]), yt[vai]))

    best, best_state, bad, history = val_loss(), {k: v.clone() for k, v in net.state_dict().items()}, 0, []
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tri), max(1, len(tri) // batch)):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(X[b], subj[b]), yt[b])
            loss.backward()
            opt.step()
        v = val_loss()
        history.append(v)
        if v < best - 1e-4:
            best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listeners", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3, help="one learning rate for every trained arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=None, help="subset of arms to run")
    ap.add_argument("--tag", default="", help="suffix of the results file")
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    torch.set_num_threads(args.jobs)
    L = args.listeners
    K = len(L)
    t0 = time.time()

    data = Parallel(n_jobs=min(K, args.jobs))(delayed(listener_data)(i) for i in L)
    X = torch.from_numpy(np.concatenate([d["bands"] for d in data]))  # (N, bands, ch, samples)
    y = np.concatenate([d["y"] for d in data])
    subj = torch.as_tensor(np.concatenate([np.full(len(d["y"]), k) for k, d in enumerate(data)]))
    tr, va, te = (np.concatenate([d[k] for d in data]) for k in ("train", "val", "test"))
    n_ch = X.shape[2]
    print(f"{K} listeners, {len(y)} windows (train {tr.sum()}, validation {va.sum()}, test {te.sum()}); data in {time.time() - t0:.0f} s", flush=True)

    pooled = joblib.load(ARTIFACTS / f"csp_pooled_k{K}_split-temporal.joblib")["csps"]
    aligned = joblib.load(ARTIFACTS / f"csp_pooled+align_k{K}_split-temporal.joblib")
    per_csps = [joblib.load(ARTIFACTS / f"csp_per-listener_s{i:02d}_split-temporal.joblib") for i in L]
    align_mats = np.stack([aligned["align"][i] for i in L])
    f_pooled = csp_filters(pooled)[None]
    f_aligned = csp_filters(aligned["csps"])[None]
    f_per = np.stack([csp_filters(c) for c in per_csps])  # (K, bands, comp, ch)

    def new(**kw):
        return SubjectFBCSPNet(K, len(BANDS), n_ch, N_COMP, N_SONGS, **kw)

    # name: (initialisation of the spatial filters, subject layer, train?, extra)
    #   init   random | pooled (pooled CSP) | aligned (CSP fitted after alignment) | per-listener (CSPs of each listener)
    #   layer  None | lowrank | full (identity start, or the alignment matrices for init 'aligned')
    ARMS = {
        "pooled-frozen": ("pooled", None, False, {}),
        "aligned-frozen": ("aligned", "full", False, {}),
        "per-listener-frozen": ("per-listener", None, False, dict(head_per_subject=True)),
        "per-listener-shared-head": ("per-listener", None, True, {}),
        "random-none": ("random", None, True, {}),
        "random-lowrank": ("random", "lowrank", True, {}),
        "random-full": ("random", "full", True, {}),
        "pooled-none": ("pooled", None, True, {}),
        "pooled-lowrank": ("pooled", "lowrank", True, {}),
        "pooled-full": ("pooled", "full", True, {}),
        "aligned-fixed": ("aligned", "full", True, dict(fix_layer=True)),
        "aligned-full": ("aligned", "full", True, {}),
        # The subject layer starts as the map that turns the pooled CSP filters into each listener's own CSP filters
        # (A_s = I + pinv(W) (F_s - W), so W A_s = F_s); the network then starts as the per-listener FBCSP with a shared head.
        "listenermap-frozen": ("pooled", "full", True, dict(listener_map=True, fix_layer=True)),
        "listenermap-trainable": ("pooled", "full", True, dict(listener_map=True)),
    }

    def build(name):
        """(network, train?, random head?, per-subject head?)."""
        init, layer, do_train, extra = ARMS[name]
        per_head = extra.get("head_per_subject", False)
        net = new(subject_layer=layer, spatial_per_subject=(init == "per-listener"), head_per_subject=per_head)
        net.set_spatial({"pooled": f_pooled, "aligned": f_aligned, "per-listener": f_per}.get(init, net.spatial.detach().numpy()))
        if layer == "full":
            if extra.get("listener_map"):
                W = f_pooled[0].reshape(-1, n_ch)  # (bands * comp, channels): full row rank, so W pinv(W) = I
                mats = np.stack([np.eye(n_ch) + np.linalg.pinv(W) @ (f_per[k].reshape(-1, n_ch) - W) for k in range(K)])
            else:
                mats = align_mats if init == "aligned" else np.stack([np.eye(n_ch)] * K)
            net.set_subject_matrices(mats)
        if extra.get("fix_layer"):
            net.A.requires_grad_(False)
        return net, do_train, init == "random", per_head

    results = {}
    for name in args.arms or list(ARMS):
        set_seed(args.seed)  # random initialisations depend on the seed
        net, do_train, random_head, per_subject_head = build(name)
        lr = args.lr if do_train else None
        fit_head(net, X, y, subj, tr, va, per_subject_head, random_head=random_head)
        before = per_listener_accuracy(net, X, y, subj, te, K)
        record = dict(init_test=before)
        if lr is not None:
            history = train(net, X, y, subj, tr, va, lr, args.epochs, patience=args.patience, seed=args.seed)
            record.update(test=per_listener_accuracy(net, X, y, subj, te, K), val=per_listener_accuracy(net, X, y, subj, va, K), epochs=len(history))
        else:
            record.update(test=before, val=per_listener_accuracy(net, X, y, subj, va, K), epochs=0)
        results[name] = record
        print(f"{name:<30} init {np.mean(record['init_test']):.3f} -> test {np.mean(record['test']):.3f} (validation {np.mean(record['val']):.3f}, {record['epochs']} epochs) {np.round(record['test'], 2).tolist()}   [{time.time() - t0:.0f} s]", flush=True)
        (ARTIFACTS / f"stage2_k{K}{args.tag}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
