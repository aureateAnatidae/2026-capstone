from pathlib import Path

import torch

from sandbox.paths import artifact_dir

cuda = torch.cuda.is_available()
device = "cuda" if cuda else "cpu"
if cuda:
    torch.backends.cudnn.benchmark = True

# Everything the main pipeline writes is named
#     <MODEL_NAME>_<MODEL_ARCH>_s<NN>_<artifact>.<ext>
# e.g. 1sub_3song_shallow_s03_weights.pt, 1sub_3song_shallow_s03_loss_curve.png
# so runs with a different scope, architecture or subject never overwrite each other.
# Weights and plots are written to artifacts/ next to this file (see ARTIFACT_DIR).
MODEL_NAME = "1sub_3song"  # data scope: <subjects per model>sub_<songs>song
MODEL_ARCH = "shallow"  # architecture, a key of sandbox.train.MODELS: "eegnet" or "shallow"

DATA_PATH = Path("data")  # directory path of the data files for our computations
RANDOM_STATE = 42  # random computational methods take a seed for reproducibility
MODEL_SEED = 42  # seed for the model: weight initialisation, dropout and batch order

PLOT = True  # show the plots
ARTIFACT_DIR = artifact_dir(__file__)  # what the main pipeline generates: src/sandbox/artifacts/
PLOT_OUTPUT_DIR = ARTIFACT_DIR / "plots"
WEIGHTS_DIR = ARTIFACT_DIR / "weights"


def run_name(subject: int) -> str:
    """Prefix of every file of one subject's run, e.g. 1sub_3song_shallow_s03."""
    return f"{MODEL_NAME}_{MODEL_ARCH}_s{subject:02d}"


def model_path(run: str = MODEL_NAME) -> Path:
    """Where the weights of run `run` are saved, e.g. weights/<run>_weights.pt."""
    return WEIGHTS_DIR / f"{run}_weights.pt"


def plot_path(name: str, run: str = MODEL_NAME) -> Path:
    """Where a plot called `name` is saved, e.g. plots/<run>_loss_curve (.png is added)."""
    return PLOT_OUTPUT_DIR / f"{run}_{name}"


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
