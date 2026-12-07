import logging

import mne
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sandbox.config import PLOT, PLOT_OUTPUT_DIR, RANDOM_STATE, TRAIN
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess
from sandbox.train import eeg_classifier, eegnet_model
from sandbox.visualization import plot_loss_curve, plot_deeplift

downsample_sfreq = 250
# epoch_length_s = 2

logger = logging.getLogger(__name__)


# TODO: Remove sections without music
def main():
    logger.info("Loading data for one subject only; subject 1")
    df: pd.DataFrame = LoadMUSIN_G(subject_slice=slice(1, 2))

    preprocess(df)

    logger.info("Splitting data")
    epoch, song, subject = [], [], []
    for index, row in df.iterrows():

        # Simple trinary task
        if row["song_name"] in ["Mor Bani thanghat Kare", "Trip to the lonely planet", "Fallin"]:
            ep = mne.make_fixed_length_epochs(row["raw"].copy(), duration=1, overlap=0)
            epoch.append(ep.get_data())
            song.append([row["song_name"]] * len(ep))
            subject.append([row["subject"]] * len(ep))

    epoch = np.concatenate(epoch).astype(np.float32)
    song = np.concatenate(song)
    subject = np.concatenate(subject)

    X_train, X_test, y_train, y_test = train_test_split(
        epoch, song, test_size=0.2, stratify=song, random_state=RANDOM_STATE
    )
    le = LabelEncoder()
    le.fit(song)
    y_enc = le.transform(song)

    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    model = eegnet_model(epoch, song)
    clf = eeg_classifier(model)

    if TRAIN:
        clf.fit(X_train, y_train_enc)
        torch.save(model.state_dict(), "eegnet_classify_song_1sub.pt")

        if PLOT:
            loss_curve_plot = plot_loss_curve(clf)
            loss_curve_plot.savefig(PLOT_OUTPUT_DIR / "1sub_loss_curve")
    else:
        model.load_state_dict(
            torch.load("eegnet_classify_song_3class_1sub.pt", weights_only=True)
        )

        model.eval()
        clf.initialize()

    from braindecode.visualization import plot_confusion_matrix
    from sklearn.metrics import accuracy_score, confusion_matrix

    score = accuracy_score(y_test_enc, clf.predict(X_test))
    print("Test Accuracy:", score)

    score = accuracy_score(y_train_enc, clf.predict(X_train))
    print("Train Accuracy:", score)

    if PLOT:
        logger.info("Plotting DeepLift topographic map")
        eeg_info = df["raw"].iloc[0].info
        deeplift_plot = plot_deeplift(
            clf.module_, X_test, y_test_enc, eeg_info, title="DeepLIFT: all test epochs"
        )
        deeplift_plot.savefig(PLOT_OUTPUT_DIR / "3class_1sub_deeplift", bbox_inches="tight")

    if PLOT:
        logger.info("Plotting confusion matrix on the test set")
        # sklearn: rows = true songs, columns = predicted. braindecode's plot transposes
        # this (predictions on the y-axis, targets on the x-axis); labels follow `le`.
        cm = confusion_matrix(
            y_test_enc, clf.predict(X_test), labels=np.arange(len(le.classes_))
        )
        confusion_matrix_plot = plot_confusion_matrix(
            cm,
            class_names=le.classes_,
            figsize=(11, 11),
            rotate_row_labels=0,
            rotate_col_labels=45,
            class_names_fontsize=9,
        )
        confusion_matrix_plot.savefig(
            PLOT_OUTPUT_DIR / "3class_1sub_confusion_matrix", bbox_inches="tight"
        )
