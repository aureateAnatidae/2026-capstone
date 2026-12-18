"""Summary of a calibrate_regularised.py run against the FBCSP + SVM / LR baselines on the same labelled windows.

Per listener, accuracies are averaged over the draws; the tables then average over the held-out listeners, and
"listeners ahead" counts how many of them have a higher mean accuracy than FBCSP + SVM. With 4 listeners there is no
useful significance test, so per-listener values are shown instead.

Run:  python experiments/calibration_regularised/summarize.py --tag run1
Writes artifacts/summary_<tag>.txt next to this file.
"""

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "artifacts"
ARMS = ["control", "lr 0.003", "lr 0.01", "lr 0.03", "lr 0.1", "tuned lr", "+ wd", "+ dropout", "+ crops", "+ all", "ensemble x5"]
BASELINES = ["FBCSP + SVM", "band-power LR"]
CAP = {"control": 600}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cal = json.loads((OUT / f"calibration_{args.tag}.json").read_text())
    base = {(r["listener"], r["size"], r["draw"]): r for r in json.loads((OUT / f"baselines_{args.tag}.json").read_text())}
    rows = [dict(r, **{k: v for k, v in base[(r["listener"], r["size"], r["draw"])].items() if k in BASELINES}) for r in cal]
    listeners = sorted({r["listener"] for r in rows})
    sizes = sorted({r["size"] for r in rows})
    arms = [a for a in ARMS if a in rows[0]]
    names = BASELINES + arms
    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    def per_listener(name, n):
        return np.array([np.mean([r[name] for r in rows if r["listener"] == h and r["size"] == n]) for h in listeners])

    draws = len({r["draw"] for r in rows})
    out(f"held-out listeners {listeners}, {draws} draws per cell, chance 0.083. Accuracy (mean over listeners of the per-listener mean over draws)\n")
    out(f"{'labelled per song':<20}" + "".join(f"{n:>9}" for n in sizes) + f"{'5 -> 40':>10}")
    for name in names:
        m = [per_listener(name, n).mean() for n in sizes]
        out(f"{name:<20}" + "".join(f"{v:>9.3f}" for v in m) + f"{m[-1] - m[0]:>+10.3f}")

    out("\nDifference to FBCSP + SVM on the same windows (mean over listeners); listeners ahead of FBCSP + SVM in brackets")
    out(f"{'':<20}" + "".join(f"{n:>14}" for n in sizes) + f"{'5 -> 40 gain':>14}")
    for name in ["band-power LR"] + arms:
        cells, gains = [], []
        for n in sizes:
            d = per_listener(name, n) - per_listener("FBCSP + SVM", n)
            cells.append(f"{d.mean():+.3f} ({(d > 0).sum()}/{len(d)})")
        g = (per_listener(name, sizes[-1]) - per_listener(name, sizes[0])) - (per_listener("FBCSP + SVM", sizes[-1]) - per_listener("FBCSP + SVM", sizes[0]))
        out(f"{name:<20}" + "".join(f"{c:>14}" for c in cells) + f"{g.mean():>+10.3f} ({(g > 0).sum()}/{len(g)})")

    out("\nPer listener (mean over draws): FBCSP + SVM | tuned lr | + all (regularised)")
    for h in listeners:
        out(f"listener {h:>2}: " + "   ".join(f"{n:>2}/song {np.mean([r['FBCSP + SVM'] for r in rows if r['listener'] == h and r['size'] == n]):.2f} | {np.mean([r['tuned lr'] for r in rows if r['listener'] == h and r['size'] == n]):.2f} | {np.mean([r['+ all'] for r in rows if r['listener'] == h and r['size'] == n]):.2f}" for n in sizes))

    out("\nRegulariser effect at the chosen learning rate: arm minus 'tuned lr', mean over listeners (listeners where it is higher)")
    for name in ["+ wd", "+ dropout", "+ crops", "+ all"] + (["ensemble x5"] if "ensemble x5" in arms else []):
        cells = []
        for n in sizes:
            d = per_listener(name, n) - per_listener("tuned lr", n)
            cells.append(f"{d.mean():+.3f} ({(d > 0).sum()}/{len(d)})")
        out(f"{name:<20}" + "".join(f"{c:>14}" for c in cells))

    out("\nOptimisation: share of cells in which the step budget bound (best validation loss at the last step)")
    for name, cap in [("control", 600)] + [(f"lr {lr:g}", 3000) for lr in (3e-3, 1e-2, 3e-2, 1e-1)] + [(a, 3000) for a in ["+ wd", "+ dropout", "+ crops", "+ all"]]:
        if name in rows[0]:
            out(f"{name:<12} {np.mean([r[f'steps: {name}'] >= cap - 5 for r in rows]):.2f}   median steps to best {np.median([r[f'steps: {name}'] for r in rows]):.0f}")
    star = [r["lr*"] for r in rows]
    out("chosen lr* (lowest early-stopping loss): " + ", ".join(f"{lr:g}: {star.count(lr)} of {len(star)}" for lr in sorted(set(star))))
    (OUT / f"summary_{args.tag}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
