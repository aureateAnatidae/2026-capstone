from pathlib import Path

import torch

cuda = torch.cuda.is_available()
device = "cuda" if cuda else "cpu"
if cuda:
    torch.backends.cudnn.benchmark = True

MODEL_NAME = "1sub_3sub" # prefix for model weights and plot files

DATA_PATH = Path("data")  # directory path of the data files for our computations
RANDOM_STATE = 42  # random computational methods take a seed for reproducibility

PLOT = True  # show the plots
PLOT_OUTPUT_DIR = Path("plot")  # directory path to save plots

# Set to True if you want to train the model, otherwise attempt to load model from .pt files
TRAIN = True

SONG_NAMES = {
    1: "Trip to the lonely planet",
    2: "Sail",
    3: "Concept 15",
    4: "Aurore",
    5: "Proof",
    6: "Glider",
    7: "Raag Bihag",
    8: "Albela sajan",
    9: "Mor Bani thanghat Kare",
    10: "Fallin",
    11: "Fly Kicks",
    12: "JB",
}
