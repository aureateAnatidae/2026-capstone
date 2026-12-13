"""
Before/after preprocessing plots (like the one the pipeline draws) for chosen songs of one
subject. `preprocess()` only draws the first recording; this draws any.

Run from the repository root:

    uv run python scripts/plot_preprocessing_subject.py                         # subject 2, songs 9 and 10
    uv run python scripts/plot_preprocessing_subject.py --subject 2 --songs 1 9 10
    uv run python scripts/plot_preprocessing_subject.py --window 10 100

Songs are session numbers (= song numbers): 1 Trip to the lonely planet, 9 Mor Bani
thanghat Kare, 10 Fallin. Plots go to src/sandbox/artifacts/plots/ named
<MODEL_NAME>_<MODEL_ARCH>_s<NN>_preprocessing_before_after_<song>.png.
"""

import argparse
import logging
import re

import mne

from sandbox.config import plot_path, run_name
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess
from sandbox.visualization import plot_preprocessing_comparison, save_figure

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=2, help="participant number (1-based)")
    ap.add_argument("--songs", type=int, nargs="+", default=[9, 10], help="session/song numbers")
    ap.add_argument("--window", type=float, nargs=2, default=[10, 100], help="seconds shown")
    args = ap.parse_args()

    df = LoadMUSIN_G(subject_slice=slice(args.subject - 1, args.subject), sessions=args.songs)
    before = [raw.copy() for raw in df["raw"]]  # the recording as loaded, before any step
    # The figure is drawn in volts (the plot function converts to microvolts itself)
    preprocess(df, plot=False, scale=False)

    for (_, row), raw_before in zip(df.iterrows(), before):
        fig = plot_preprocessing_comparison(
            raw_before,
            row["raw"],
            window_s=tuple(args.window),
            title=f'Preprocessing: subject {row["subject"]}, "{row["song_name"]}"',
        )
        slug = re.sub(r"[^a-z0-9]+", "_", row["song_name"].lower()).strip("_")
        out = save_figure(fig, plot_path(f"preprocessing_before_after_{slug}", run_name(args.subject)))
        logger.info("saved %s", out)


if __name__ == "__main__":
    main()
