"""Export the held-out calibration curves as a small tracked JSON for the results notebook.

Reads the gitignored artifacts of stage4_calibrate.py (step-budget runs and the first, short recipe) and the
20-listener network of stage3_scale.py, and writes results/calibration_curves.json: per held-out listener and
labelled-windows-per-song size, the mean over the random draws of the calibrated layer (layer only, layer + head),
the band-power logistic regression and the FBCSP + SVM from scratch, the zero-shot accuracies, and the accuracy of
the jointly trained network.

Run:  python experiments/subject_layer_fbcspnet/export_results.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ARTIFACTS = HERE / "artifacts"
STEM = "stage4_ckpt_k20_random-lowrank_heldout-2-7-12-17_seed0"
HELDOUT = [2, 7, 12, 17]
SIZES = [5, 10, 20, 40, 0]


def load(names):
    rows = []
    for name in names:
        rows += json.loads((ARTIFACTS / name).read_text())
    return rows


def mean_over_draws(rows, listener, size, key):
    v = [r[key] for r in rows if r["listener"] == listener and r["size"] == size and key in r and not np.isnan(r[key])]
    return float(np.mean(v)) if v else None


def main():
    new = load([f"{STEM}_steps.json"] + [f"{STEM}_steps_{h}.json" for h in (7, 12, 17)])
    old = load([f"{STEM}.json"])
    joint = json.loads((ARTIFACTS / "stage3_k20_random-lowrank_seed0.json").read_text())["test"]
    out = dict(
        listeners=HELDOUT,
        sizes=SIZES,
        note="Mean over random draws of the labelled windows (2 draws per size for the step-budget runs). Size 0 = all training windows.",
        zero_shot={
            "identity": {str(h): [r["layer"] for r in new if r["listener"] == h and r["size"] == -1][0] for h in HELDOUT},
            "mean_layer": {str(h): [r["mean_layer"] for r in new if r["listener"] == h and r["size"] == -1][0] for h in HELDOUT},
        },
        curves={
            name: {str(n): [mean_over_draws(rows, h, n, key) for h in HELDOUT] for n in SIZES}
            for name, rows, key in [
                ("layer", new, "layer"),
                ("layer+head", new, "layer+head"),
                ("layer, first recipe (at most 60 steps)", old, "layer"),
                ("band-power LR", new, "band-power LR"),
                ("FBCSP + SVM", new, "FBCSP + SVM"),
            ]
        },
        joint_network={str(h): float(joint[h - 1]) for h in HELDOUT},
        per_listener_fbcsp_svm_all_windows={"2": 0.62, "7": 0.52, "12": 0.83, "17": 0.79},
    )
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "calibration_curves.json").write_text(json.dumps(out, indent=1))
    print("wrote results/calibration_curves.json")
    for name, c in out["curves"].items():
        print(f"{name:<42}", {n: round(float(np.mean([v for v in c[str(n)] if v is not None])), 3) if any(v is not None for v in c[str(n)]) else None for n in SIZES})


if __name__ == "__main__":
    main()
