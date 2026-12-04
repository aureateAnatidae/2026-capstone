from braindecode.datautil import infer_signal_properties
from braindecode.models import EEGNet

max_epochs = 300
batch_size = 64

lr = 0.001
weight_decay = 0

seed = 42


def eegnet_model(X, y):
    sig_props = infer_signal_properties(X, y, mode="classification")

    eegnet_model = EEGNet(
        n_chans=sig_props["n_chans"],
        n_outputs=sig_props["n_outputs"],
        n_times=sig_props["n_times"],
        final_conv_length="auto",
        F1=8,
        D=2,
        drop_prob=0.5
    )
    return eegnet_model
