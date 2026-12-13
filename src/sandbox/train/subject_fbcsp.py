"""FBCSP as a network, with an optional per-subject layer in front.

The structure is ShallowFBCSPNet's (spatial convolution over all channels, squaring, average pooling,
log, linear classifier) with the filter bank made explicit: the input is the window already band-passed
into n_bands bands, each band has its own spatial filters, and the pooling is over the whole window, so
the log-variance features are exactly those of a filter-bank CSP. That makes it possible to initialise
every parameter from a fitted FBCSP (CSP filters, a logistic-regression head) and to check that the
network then reproduces it.

    x (batch, bands, channels, samples), subject (batch,)
      -> subject layer          x' = A_s x          (none, low-rank + diagonal, or a full matrix per subject)
      -> spatial filters        z[b, k, m] = sum_c W[k, m, c] x'[b, k, c]   (shared, or per subject)
      -> log mean square        v[b, k, m] = log mean_t z[b, k, m, t]^2
      -> standardise, linear    logits = head(v)                          (shared, or per subject)
"""

import torch
from torch import nn

MIN_POWER = 1e-22  # log(MIN_POWER) is about -50, where the feature clamp of the fitted models lies


class SubjectFBCSPNet(nn.Module):
    def __init__(
        self,
        n_subjects,
        n_bands,
        n_channels,
        n_comp,
        n_classes,
        subject_layer=None,
        subject_rank=16,
        spatial_per_subject=False,
        head_per_subject=False,
    ):
        super().__init__()
        if subject_layer not in (None, "lowrank", "full"):
            raise ValueError("subject_layer must be None, 'lowrank' or 'full'")
        self.n_subjects, self.n_bands, self.n_comp = n_subjects, n_bands, n_comp
        self.subject_layer, self.spatial_per_subject, self.head_per_subject = subject_layer, spatial_per_subject, head_per_subject
        n_feat = n_bands * n_comp

        if subject_layer == "lowrank":  # A_s = I + diag(gain_s) + U_s V_s^T, starting at the identity
            self.gain = nn.Parameter(torch.zeros(n_subjects, n_channels))
            self.U = nn.Parameter(torch.zeros(n_subjects, n_channels, subject_rank))
            self.V = nn.Parameter(torch.randn(n_subjects, n_channels, subject_rank) * 0.01)
        elif subject_layer == "full":  # A_s, starting at the identity
            self.A = nn.Parameter(torch.eye(n_channels).repeat(n_subjects, 1, 1))

        n_spatial = n_subjects if spatial_per_subject else 1
        self.spatial = nn.Parameter(torch.randn(n_spatial, n_bands, n_comp, n_channels) / n_channels**0.5)

        n_head = n_subjects if head_per_subject else 1
        self.register_buffer("mean", torch.zeros(n_head, n_feat))
        self.register_buffer("std", torch.ones(n_head, n_feat))
        self.weight = nn.Parameter(torch.randn(n_head, n_classes, n_feat) / n_feat**0.5)
        self.bias = nn.Parameter(torch.zeros(n_head, n_classes))

    def apply_subject_layer(self, x, subject):
        if self.subject_layer == "lowrank":
            out = x * (1 + self.gain[subject])[:, None, :, None]
            vx = torch.einsum("bcr,bkct->bkrt", self.V[subject], x)
            return out + torch.einsum("bcr,bkrt->bkct", self.U[subject], vx)
        if self.subject_layer == "full":
            return torch.einsum("bcd,bkdt->bkct", self.A[subject], x)
        return x

    def features(self, x, subject):
        """Log-variance features (batch, bands * n_comp) before standardisation."""
        x = self.apply_subject_layer(x, subject)
        if self.spatial_per_subject:
            z = torch.einsum("bkmc,bkct->bkmt", self.spatial[subject], x)
        else:
            z = torch.einsum("kmc,bkct->bkmt", self.spatial[0], x)
        return torch.log((z**2).mean(dim=-1).clamp_min(MIN_POWER)).flatten(1)

    def forward(self, x, subject):
        v = self.features(x, subject)
        h = subject if self.head_per_subject else torch.zeros_like(subject)
        f = (v - self.mean[h]) / self.std[h]
        return torch.einsum("bf,bcf->bc", f, self.weight[h]) + self.bias[h]

    # ---- initialisation from fitted models (all arrays numpy) ----
    @torch.no_grad()
    def set_spatial(self, filters):
        """filters: (n_spatial, bands, n_comp, channels), the CSP filters (csp.filters_[:n_comp]) of each band."""
        self.spatial.copy_(torch.as_tensor(filters, dtype=self.spatial.dtype))

    @torch.no_grad()
    def set_head(self, mean, std, coef, intercept):
        """A fitted standardiser + linear classifier: mean, std (n_head, feat); coef (n_head, classes, feat); intercept (n_head, classes)."""
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype))
        self.std.copy_(torch.as_tensor(std, dtype=self.std.dtype))
        self.weight.copy_(torch.as_tensor(coef, dtype=self.weight.dtype))
        self.bias.copy_(torch.as_tensor(intercept, dtype=self.bias.dtype))

    @torch.no_grad()
    def set_subject_matrices(self, matrices):
        """matrices: (n_subjects, channels, channels), the initial full subject layer."""
        self.A.copy_(torch.as_tensor(matrices, dtype=self.A.dtype))
