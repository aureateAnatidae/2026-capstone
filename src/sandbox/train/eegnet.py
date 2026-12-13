import random

import numpy as np
import torch
from braindecode.datautil import infer_signal_properties
from braindecode.models import EEGNet

from sandbox.config import MODEL_SEED


def set_seed(seed: int = MODEL_SEED) -> None:
    """Seed Python, NumPy and PyTorch so a model trains the same way on every run.

    Covers weight initialisation, dropout masks and the order of training batches. Call it
    right before the model is built; the data split is seeded separately by RANDOM_STATE.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def eegnet_model(X, y):
    sig_props = infer_signal_properties(X, y, mode="classification")

    eegnet_model = EEGNet(
        n_chans=sig_props["n_chans"],
        n_outputs=sig_props["n_outputs"],
        n_times=sig_props["n_times"],
        final_conv_length="auto",
        F1=16,
        D=2,
        drop_prob=0.25,
    )
    return eegnet_model
