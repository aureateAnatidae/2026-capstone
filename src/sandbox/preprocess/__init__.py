import logging

import pandas as pd

from sandbox.config import MODEL_NAME, PLOT, plot_path
from sandbox.preprocess.reduce_eog import reduce_eog
from sandbox.visualization import plot_preprocessing_comparison, save_figure

logger = logging.getLogger(__name__)


def scale_to_microvolts(raw):
    """MNE stores EEG in volts (~1e-5); networks with BatchNorm eps=1e-3 need ~unit scale."""
    return raw.apply_function(lambda x: x * 1e6, picks="eeg", verbose=False)


def preprocess(
    df: pd.DataFrame, run: str = MODEL_NAME, plot: bool | None = None, scale: bool = True
):
    """Preprocess every recording in df["raw"] in place.

    plot: draw the before/after figure of the first recording (default: config.PLOT).
    scale: convert volts to microvolts as the last step (the figure is drawn before it).
    """
    plot = PLOT if plot is None else plot
    if plot:
        PLOT_ROW = 0
        raw_before = df["raw"].iloc[PLOT_ROW].copy()

    logger.info("Dropping Cz reference channels")
    df["raw"].apply(lambda x: x.drop_channels("Cz", on_missing="ignore"))

    logger.info("Reducing EOG artifacts")
    df["raw"].apply(reduce_eog)

    logger.info("Cropping 10s of silence from the raw recording")
    df["raw"].apply(lambda x: x.crop(tmin=10.0))

    logger.info("Applying bandpass for 0.1Hz to 60Hz")
    df["raw"].apply(lambda x: x.filter(0.1, 60))

    logger.info("Applying power line filter at 50Hz")
    df["raw"].apply(lambda x: x.notch_filter(freqs=50))

    if plot:
        row = df.iloc[PLOT_ROW]

        logger.info("Comparing before and after")
        comparison_plot = plot_preprocessing_comparison(
            raw_before,
            df["raw"].iloc[PLOT_ROW],
            window_s=(10, 100),
            title=f'Preprocessing: subject {row["subject"]}, "{row["song_name"]}"',
        )
        save_figure(comparison_plot, plot_path("preprocessing_before_after", run))

    if scale:
        logger.info("Scaling EEG from volts to microvolts")
        df["raw"].apply(scale_to_microvolts)
