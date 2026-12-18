"""Checks of the calibration helpers: the folded filter bank equals the network's own forward pass, and crops stay inside the window.

Run from the repository root:  PYTHONPATH=$PWD/src python experiments/calibration_regularised/check_helpers.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import calibrate_regularised as c  # noqa: E402
from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

base = SubjectFBCSPNet(20, 9, 128, 12, 12, subject_layer="lowrank")
base.load_state_dict(torch.load(c.INPUTS / c.BASE_CKPT, weights_only=False)["best_state"])
base.eval()
net = c.calibration_net(base, 1)
with torch.no_grad():
    for p in (net.gain, net.U, net.V):
        p.add_(torch.randn_like(p) * 0.05)
x = torch.randn(5, 9, 128, 125)
a, b = net(x, torch.zeros(5, dtype=torch.long)), c.logits_of(net, x)
print(f"folded filter bank equals the network's forward pass: {torch.allclose(a, b, atol=1e-4)} (max difference {float((a - b).abs().max()):.2e})")
g = np.random.default_rng(0)
ok = True
for _ in range(20):
    xc = c.random_crops(x, g)
    ok &= all(any(torch.equal(xc[i, 0, 0], x[i, 0, 0, s : s + xc.shape[-1]]) for s in range(125 - xc.shape[-1] + 1)) for i in range(5))
print("every crop is a contiguous slice of its own window:", ok)
