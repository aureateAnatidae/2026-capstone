import mne
import numpy as np
import torch
from captum.attr import DeepLift
from matplotlib import pyplot as plt

from sandbox.config import device


def deeplift_attributions(model, X, y, batch_size=256):
    """
    DeepLIFT attributions for each epoch with respect to its target class.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model in eval mode.
    X : np.ndarray, shape (n_epochs, n_chans, n_times)
    y : np.ndarray, shape (n_epochs,)
        Encoded target class for each epoch.

    Returns
    -------
    attributions : np.ndarray, shape (n_epochs, n_chans, n_times)
    deltas : np.ndarray, shape (n_epochs,)
        Convergence deltas; should be close to zero.
    """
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
            xb, baselines=torch.zeros_like(xb), target=yb, return_convergence_delta=True
        )
        attributions.append(attr.detach().cpu().numpy())
        deltas.append(delta.detach().cpu().numpy())
    return np.concatenate(attributions), np.concatenate(deltas)


def plot_attribution_topomap(values, info, ax, title):
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, cmap="Reds", show=False)
    ax.set_title(title, fontsize=9)
    return im


def plot_deeplift(model, X, y, eeg_info):
    attr, _delta = deeplift_attributions(model, X, y)

    # Channel importance: mean |attribution| over time, per epoch
    channel_importance = np.abs(attr).mean(axis=2)  # (n_epochs, n_chans)

    # Overall map across all test epochs
    fig, ax = plt.subplots(figsize=(5, 5))
    im = plot_attribution_topomap(
        channel_importance.mean(axis=0), eeg_info, ax, "DeepLIFT over all epochs"
    )
    fig.colorbar(im, ax=ax, shrink=0.7, label="mean |attribution|")
    plt.show()
