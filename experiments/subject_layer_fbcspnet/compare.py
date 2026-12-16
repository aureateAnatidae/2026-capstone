"""Paired comparison of the stage 3 networks with the per-listener models of the earlier 20-listener run.

The per-listener references are the temporal-split accuracies saved by experiments/per_listener_12way
(rounded to two decimals): FBCSP + SVM (mean 0.763) and logistic regression on log band power (mean 0.712).
Same windows and split as here (the 4-listener check of this experiment reproduced the FBCSP + SVM values
of listeners 1-4 exactly). Pooled references from the GuessTheMusic-task runs: FBCSP + SVM with shared
filters 0.378 (all listeners pooled, not per listener), two-stage logistic regression 0.711.

Run:  python experiments/subject_layer_fbcspnet/compare.py [--seeds 0 1 2]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ARTIFACTS = Path(__file__).parent / "artifacts"
FBCSP_SVM = [0.71, 0.62, 0.91, 0.92, 0.57, 0.79, 0.52, 0.94, 0.70, 0.72, 0.99, 0.83, 0.53, 0.59, 0.86, 0.87, 0.79, 0.91, 0.90, 0.61]
LR_BAND = [0.54, 0.57, 0.97, 0.79, 0.48, 0.70, 0.73, 0.97, 0.74, 0.71, 0.77, 0.72, 0.68, 0.59, 0.79, 0.70, 0.48, 0.93, 0.80, 0.61]
# The same models on the leaky random 70/30 windows (experiments/per_listener_12way, random split)
FBCSP_SVM_RANDOM = [0.98, 0.95, 0.97, 1.00, 0.90, 0.99, 0.77, 1.00, 0.97, 0.89, 0.99, 0.98, 0.81, 0.98, 0.95, 0.97, 0.93, 0.98, 0.97, 0.96]
LR_BAND_RANDOM = [0.91, 0.86, 1.00, 0.99, 0.81, 0.98, 0.86, 1.00, 0.93, 0.93, 0.98, 0.86, 0.91, 0.93, 0.85, 0.98, 0.77, 0.98, 0.93, 0.85]
ARMS = ["random-none", "random-lowrank", "random-full"]


def paired(a, b, name):
    d = np.array(a) - np.array(b)
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
    return f"vs {name}: mean difference {d.mean():+.3f}, better for {(d > 0).sum()}/{len(d)} listeners, Wilcoxon p = {p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--split", choices=["temporal", "random"], default="temporal")
    args = ap.parse_args()
    fbcsp, lr = (FBCSP_SVM, LR_BAND) if args.split == "temporal" else (FBCSP_SVM_RANDOM, LR_BAND_RANDOM)
    suffix = "" if args.split == "temporal" else f"_split-{args.split}"
    print(f"{args.split} split, references (20 listeners): per-listener FBCSP + SVM {np.mean(fbcsp):.3f}, per-listener LR on band power {np.mean(lr):.3f}\n")
    for arm in ARMS:
        runs = [json.loads(p.read_text()) for s in args.seeds if (p := ARTIFACTS / f"stage3_k20_{arm}{suffix}_seed{s}.json").exists()]
        if not runs:
            continue
        test = np.mean([r["test"] for r in runs], axis=0)  # per listener, mean over the available seeds
        seeds_means = [np.mean(r["test"]) for r in runs]
        print(f"{arm:<15} test {np.mean(test):.3f} (seeds: {np.round(seeds_means, 3).tolist()}; epochs {[r['epochs'] for r in runs]}); validation {np.mean([np.mean(r['val']) for r in runs]):.3f}")
        print("   " + paired(test, fbcsp, "per-listener FBCSP + SVM"))
        print("   " + paired(test, lr, "per-listener LR on band power"))
        print(f"   range over listeners {test.min():.2f}-{test.max():.2f}: {np.round(test, 2).tolist()}")


if __name__ == "__main__":
    main()
