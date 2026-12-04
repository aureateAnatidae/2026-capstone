import torch
from braindecode import EEGClassifier
from sklearn.preprocessing import LabelEncoder
from skorch.callbacks import EarlyStopping, EpochScoring, LRScheduler
from skorch.dataset import Dataset, ValidSplit
from skorch.helper import predefined_split
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW

from sandbox.config import RANDOM_STATE, SONG_NAMES

cuda = torch.cuda.is_available()
device = "cuda" if cuda else "cpu"
if cuda:
    torch.backends.cudnn.benchmark = True

max_epochs = 120
batch_size = 64

lr = 0.001
weight_decay = 0


def eeg_classifier(model, valid_ds=None):
    # A predefined (e.g. temporal) validation set avoids leakage between neighbouring windows
    train_split = (
        predefined_split(valid_ds)
        if valid_ds is not None
        else ValidSplit(0.2, stratified=True, random_state=RANDOM_STATE)
    )
    clf = EEGClassifier(
        model,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.AdamW,
        train_split=train_split,
        optimizer__lr=lr,
        optimizer__weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        callbacks=[
            # Log train accuracy each epoch (skorch/braindecode only log valid_acc by default)
            (
                "train_acc",
                EpochScoring(
                    "accuracy",
                    lower_is_better=False,
                    on_train=True,
                    name="train_acc",
                ),
            ),
            (
                "lr_scheduler",
                LRScheduler(
                    "CosineAnnealingLR", monitor="valid_loss", T_max=max_epochs - 1
                ),
            ),
        ],
        device=device,
        classes=[SONG_NAMES[i] for i in range(1, 13)],
    )
    return clf
