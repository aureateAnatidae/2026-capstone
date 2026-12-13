"""Does SubjectFBCSPNet, initialised from a fitted CSP and logistic regression, reproduce them?

Listener 1, two bands, temporal split. The frozen network's logits must match the decision function of
the scikit-learn pipeline, and the same must hold with a per-subject spatial layer and head and with a
full subject layer set to the identity. Run before trusting any trained arm.

Run:  python experiments/subject_layer_fbcspnet/check_init.py
"""

import sys
from pathlib import Path

import mne
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import N_COMP, csp_features, fit_csp, listener_data, select_lr  # noqa: E402

from sandbox.train.subject_fbcsp import SubjectFBCSPNet  # noqa: E402

mne.set_log_level("ERROR")
d = listener_data(1)
y, tr, va, te = d["y"], d["train"], d["val"], d["test"]
bands = [1, 5]  # 8-12 Hz and 24-28 Hz
B = d["bands"][:, bands]  # (n, 2, 128, 125)
csps = [fit_csp(B[tr, k], y[tr]) for k in range(len(bands))]
F = csp_features(csps, [B[:, k] for k in range(len(bands))])
lr, C = select_lr(F, y, tr, va)
scaler, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
print(f"filters_ shape {csps[0].filters_.shape}, patterns_ shape {csps[0].patterns_.shape}; LR C={C}, test accuracy {lr.score(F[te], y[te]):.3f}")

filters = np.stack([c.filters_[:N_COMP] for c in csps])[None]  # (1, bands, comp, ch)
X = torch.as_tensor(B[te])
subject = torch.zeros(len(X), dtype=torch.long)
reference = lr.decision_function(F[te])

for name, kwargs in {
    "shared": dict(),
    "per-subject spatial and head": dict(spatial_per_subject=True, head_per_subject=True),
    "full subject layer (identity)": dict(subject_layer="full"),
    "low-rank subject layer (identity)": dict(subject_layer="lowrank"),
}.items():
    net = SubjectFBCSPNet(1, len(bands), B.shape[2], N_COMP, 12, **kwargs)
    net.set_spatial(filters)
    net.set_head(scaler.mean_[None], scaler.scale_[None], clf.coef_[None], clf.intercept_[None])
    if net.subject_layer == "full":
        net.set_subject_matrices(np.eye(B.shape[2])[None])
    with torch.no_grad():
        logits = net(X, subject).numpy()
    diff = np.abs(logits - reference).max()
    agree = np.mean(logits.argmax(1) == reference.argmax(1))
    print(f"{name:<36} max |logit difference| {diff:.2e}; prediction agreement {agree:.4f}; accuracy {np.mean(logits.argmax(1) == y[te]):.3f}")
