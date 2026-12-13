from .classifier import eeg_classifier
from .eegnet import eegnet_model, set_seed
from .shallow_fbcsp import shallow_fbcsp_model

# Architectures selectable with config.MODEL_ARCH
MODELS = {"eegnet": eegnet_model, "shallow": shallow_fbcsp_model}
