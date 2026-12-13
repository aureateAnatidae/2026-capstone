"""Merge the per-listener JSON files of stage4_calibrate.py and print the held-out calibration table.

Step-budget recipe (up to 600 steps at every size): artifacts/stage4_<ckpt>_steps.json (listener 2) and
..._steps_<listener>.json (the others, run in parallel). Old recipe (at most 60 epochs, i.e. at most 60 steps
below 128 fit windows): artifacts/stage4_<ckpt>.json. Means are over the held-out listeners; per listener, over
the random draws of the labelled windows (2 draws per size for the step-budget runs, 3 for the old ones).

Run:  python experiments/subject_layer_fbcspnet/stage4_summary.py
"""

import json
from pathlib import Path

import numpy as np

ARTIFACTS = Path(__file__).parent / "artifacts"
STEM = "stage4_ckpt_k20_random-lowrank_heldout-2-7-12-17_seed0"
HELDOUT = [2, 7, 12, 17]
SIZES = [5, 10, 20, 40, 0]
FBCSP_SVM = {2: 0.62, 7: 0.52, 12: 0.83, 17: 0.79}  # per-listener FBCSP + SVM, all windows, temporal split (earlier run)
LR_BAND = {2: 0.57, 7: 0.73, 12: 0.72, 17: 0.48}


def load(names):
    rows = []
    for name in names:
        p = ARTIFACTS / name
        if p.exists():
            rows += json.loads(p.read_text())
    return rows


def per_listener(rows, size, key):
    out = []
    for h in HELDOUT:
        v = [r[key] for r in rows if r["listener"] == h and r["size"] == size and key in r and not np.isnan(r[key])]
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)


def fmt(a):
    return " ".join("-" if np.isnan(x) else f"{x:.2f}" for x in a)


def main():
    new = load([f"{STEM}_steps.json"] + [f"{STEM}_steps_{h}.json" for h in (7, 12, 17)])
    old = load([f"{STEM}.json"])
    present = sorted({r["listener"] for r in new})
    print(f"step-budget runs present for listeners {present}")
    zero = {key: np.array([[r[key] for r in new if r["listener"] == h and r["size"] == -1][0] if any(r["listener"] == h and r["size"] == -1 for r in new) else np.nan for h in HELDOUT]) for key in ("layer", "mean_layer")}
    print(f"zero-shot (chance 0.083), listeners {HELDOUT}: identity layer {fmt(zero['layer'])} (mean {np.nanmean(zero['layer']):.3f}); mean of the training listeners' layers {fmt(zero['mean_layer'])} (mean {np.nanmean(zero['mean_layer']):.3f})")
    print(f"references with these listeners in training (all windows): per-listener FBCSP + SVM {np.mean(list(FBCSP_SVM.values())):.3f}, per-listener LR on band power {np.mean(list(LR_BAND.values())):.3f}, 20-listener network 0.748\n")

    cols = [("layer (steps)", new, "layer"), ("layer+head (steps)", new, "layer+head"), ("layer (old, <=60 steps)", old, "layer"), ("band-power LR", new, "band-power LR"), ("FBCSP + SVM", new, "FBCSP + SVM")]
    print(f"{'per song':<9}" + "".join(f"{c[0]:>24}" for c in cols) + f"{'steps to best (layer)':>24}")
    for n in SIZES:
        cells = [np.nanmean(per_listener(rows, n, key)) if not np.all(np.isnan(per_listener(rows, n, key))) else np.nan for _, rows, key in cols]
        steps = np.mean([r["steps"] for r in new if r["size"] == n]) if any(r["size"] == n for r in new) else np.nan
        print(f"{n or 'all':<9}" + "".join(f"{'-':>24}" if np.isnan(c) else f"{c:>24.3f}" for c in cells) + f"{steps:>24.0f}")

    print(f"\nper listener {HELDOUT} (step-budget recipe):")
    for n in SIZES:
        print(f"{n or 'all':>4}/song  layer {fmt(per_listener(new, n, 'layer'))} | layer+head {fmt(per_listener(new, n, 'layer+head'))} | band-power LR {fmt(per_listener(new, n, 'band-power LR'))} | FBCSP + SVM {fmt(per_listener(new, n, 'FBCSP + SVM'))}")

    print("\ncriteria written down before the run (held-out listeners where calibrated layer beats the baseline at the same size):")
    for n in SIZES:
        layer, lr, fb = per_listener(new, n, "layer"), per_listener(new, n, "band-power LR"), per_listener(new, n, "FBCSP + SVM")
        ok_lr = int(np.sum(layer > lr))
        ok_fb = int(np.sum(layer[~np.isnan(fb)] > fb[~np.isnan(fb)])) if np.any(~np.isnan(fb)) else None
        print(f"{n or 'all':>4}/song  above band-power LR for {ok_lr}/{int(np.sum(~np.isnan(layer)))} listeners" + (f", above FBCSP + SVM for {ok_fb}/{int(np.sum(~np.isnan(fb)))}" if ok_fb is not None else ""))


if __name__ == "__main__":
    main()
