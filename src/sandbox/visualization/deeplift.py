import logging

import mne
import numpy as np
import torch
from captum.attr import DeepLift
from matplotlib import pyplot as plt

from sandbox.config import device

logger = logging.getLogger(__name__)


def deeplift_attributions(model, X, y, batch_size=256):
    """
    DeepLIFT attributions for each epoch with respect to its target class.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model. It is switched to eval mode for the attribution (BatchNorm must
        use its running statistics and Dropout must be off) and restored afterwards.
    X : np.ndarray, shape (n_epochs, n_chans, n_times)
    y : np.ndarray, shape (n_epochs,)
        Encoded target class for each epoch.

    Returns
    -------
    attributions : np.ndarray, shape (n_epochs, n_chans, n_times)
    deltas : np.ndarray, shape (n_epochs,)
        Convergence deltas; should be close to zero.
    """
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError(
            f"`y` must be integer-encoded class indices, got dtype {y.dtype}; "
            "encode song names with the fitted LabelEncoder first."
        )

    was_training = model.training
    model = model.to(device).eval()
    try:
        dl = DeepLift(model)
        attributions, deltas = [], []
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(
                X[start : start + batch_size], dtype=torch.float32, device=device
            )
            yb = torch.as_tensor(
                y[start : start + batch_size], dtype=torch.long, device=device
            )
            attr, delta = dl.attribute(
                xb,
                baselines=torch.zeros_like(xb),
                target=yb,
                return_convergence_delta=True,
            )
            attributions.append(attr.detach().cpu().numpy())
            deltas.append(delta.detach().cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(attributions), np.concatenate(deltas)


def plot_attribution_topomap(values, info, ax, title):
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, cmap="Reds", show=False)
    ax.set_title(title, fontsize=9)
    return im


def plot_deeplift(model, X, y, eeg_info, title="DeepLIFT: all epochs"):
    """
    Topographic map of mean |DeepLIFT attribution| per channel.

    X and y are the epochs to explain and their integer-encoded true classes (use test
    epochs to explain generalisation). `eeg_info` must describe the channels of X in
    order. Returns the matplotlib Figure; the caller saves or shows it.
    """
    attr, delta = deeplift_attributions(model, X, y)
    max_delta = np.abs(delta).max()
    logger.info("DeepLIFT max |convergence delta|: %.3g", max_delta)
    if max_delta > 1e-3:
        # Seen with layers captum has no DeepLIFT rule for (e.g. ShallowFBCSPNet's Square
        # and SafeLog): the attributions then do not sum to the output difference.
        logger.warning(
            "DeepLIFT convergence delta is %.3g (should be ~0): the attributions for this "
            "model are only approximate, read the map with care.",
            max_delta,
        )

    # Channel importance: mean |attribution| over time, per epoch
    channel_importance = np.abs(attr).mean(axis=2)  # (n_epochs, n_chans)

    # Overall map across all epochs
    fig, ax = plt.subplots(figsize=(5, 5))
    im = plot_attribution_topomap(channel_importance.mean(axis=0), eeg_info, ax, title)
    fig.colorbar(im, ax=ax, shrink=0.7, label="mean |attribution|")
    return fig
