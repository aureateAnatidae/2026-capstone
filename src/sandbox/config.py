from pathlib import Path

DATA_PATH = Path("data")  # directory path of the data files for our computations
RANDOM_STATE = 42  # random computational methods take a seed for reproducibility

PLOT = True  # show the plots
PLOT_OUTPUT_DIR = Path("plot")  # directory path to save plots

# Set to True if you want to train the model, otherwise attempt to load model from .pt files
TRAIN = True
