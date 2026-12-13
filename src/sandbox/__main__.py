import argparse
import logging

import mne
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sandbox.config import (
    MODEL_ARCH,
    PLOT,
    RANDOM_STATE,
    SONG_NAMES,
    TRAIN,
    model_path,
    plot_path,
    run_name,
)
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess
from sandbox.train import MODELS, eeg_classifier, set_seed
from sandbox.visualization import plot_confusion, plot_deeplift, plot_loss_curve, save_figure

downsample_sfreq = 250
# epoch_length_s = 2

# Simple trinary task
SONGS = ["Mor Bani thanghat Kare", "Trip to the lonely planet", "Fallin"]
# Only these recordings are read from disk (sessions are numbered like the songs)
SESSIONS = sorted(num for num, name in SONG_NAMES.items() if name in SONGS)

logger = logging.getLogger(__name__)


# TODO: Remove sections without music
def run_subject(subject: int) -> dict:
    """Train and evaluate one model on one subject's recordings of the three songs.

    Everything written is named after `run` (see config.run_name): scope, architecture, subject.
    """
    run = run_name(subject)

    logger.info("Loading data for subject %d", subject)
    df = LoadMUSIN_G(subject_slice=slice(subject - 1, subject), sessions=SESSIONS)

    preprocess(df, run)

    logger.info("Splitting data")
    epoch, song, subject_ids = [], [], []
    for index, row in df.iterrows():
        if row["song_name"] in SONGS:
            ep = mne.make_fixed_length_epochs(row["raw"].copy(), duration=1, overlap=0)
            epoch.append(ep.get_data())
            song.append([row["song_name"]] * len(ep))
            subject_ids.append([row["subject"]] * len(ep))

    epoch = np.concatenate(epoch).astype(np.float32)
    song = np.concatenate(song)
    subject_ids = np.concatenate(subject_ids)

    X_train, X_test, y_train, y_test = train_test_split(
        epoch, song, test_size=0.2, stratify=song, random_state=RANDOM_STATE
    )
    le = LabelEncoder()
    le.fit(song)
    y_enc = le.transform(song)

    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    set_seed()  # MODEL_SEED: the same subject trains the same model on every run
    if MODEL_ARCH not in MODELS:
        raise ValueError(f"MODEL_ARCH {MODEL_ARCH!r} must be one of {sorted(MODELS)}")
    model = MODELS[MODEL_ARCH](epoch, song)
    clf = eeg_classifier(model)

    if TRAIN:
        clf.fit(X_train, y_train_enc)
        model_path(run).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path(run))

        if PLOT:
            save_figure(plot_loss_curve(clf), plot_path("loss_curve", run))
    else:
        model.load_state_dict(torch.load(model_path(run), weights_only=True))

        model.eval()
        clf.initialize()

    from sklearn.metrics import accuracy_score

    test_score = accuracy_score(y_test_enc, clf.predict(X_test))
    print(f"Subject {subject} Test Accuracy:", test_score)

    train_score = accuracy_score(y_train_enc, clf.predict(X_train))
    print(f"Subject {subject} Train Accuracy:", train_score)

    if PLOT:
        logger.info("Plotting DeepLift topographic map")
        eeg_info = df["raw"].iloc[0].info
        deeplift_plot = plot_deeplift(
            clf.module_, X_test, y_test_enc, eeg_info, title="DeepLIFT: all test epochs"
        )
        save_figure(deeplift_plot, plot_path("deeplift", run))

    if PLOT:
        logger.info("Plotting confusion matrix on the test set")
        confusion_plot = plot_confusion(y_test_enc, clf.predict(X_test), le.classes_)
        save_figure(confusion_plot, plot_path("confusion_matrix", run))

    return dict(subject=subject, run=run, test_acc=test_score, train_acc=train_score)


def main():
    parser = argparse.ArgumentParser(description="One model per subject, three songs")
    parser.add_argument(
        "--subjects", type=int, nargs="+", default=[2], help="participant numbers (1-based)"
    )
    args = parser.parse_args()

    results = [run_subject(subject) for subject in args.subjects]

    print("\nsubject | test acc | train acc | run name")
    for r in results:
        print(f"{r['subject']:>7} | {r['test_acc']:.3f}    | {r['train_acc']:.3f}     | {r['run']}")


if __name__ == "__main__":
    main()
