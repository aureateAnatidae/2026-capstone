import logging
from pathlib import Path

import pandas as pd

from sandbox.config import PLOT
from sandbox.load_data import LoadMUSIN_G
from sandbox.preprocess import preprocess
# from sandbox.visualization import plot_preprocessing_comparison

downsample_sfreq = 250
# epoch_length_s = 2

logger = logging.getLogger(__name__)


# TODO: Remove sections without music
def main():
    df: pd.DataFrame = LoadMUSIN_G(subject_slice=slice(0, 1))

    preprocess(df)

    X_all, y_all, groups_all = [], [], []
