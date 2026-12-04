from mne.io import Raw
from mne.preprocessing import ICA

from sandbox.config import PLOT, RANDOM_STATE


# Reduce EOG artifacts with regression
# https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html#using-a-simulated-channel-to-select-ica-components
def reduce_eog(raw: Raw):
    # Temporary high-passed raw
    raw_filt = raw.copy().filter(l_freq=1.0, h_freq=None)

    ica = ICA(n_components=15, method="fastica", max_iter=60, random_state=RANDOM_STATE)
    ica.fit(raw_filt)
    # The GSN-HydroCel-129 has a fairly special montage.
    # These electrodes are specificaly around the eyes.
    # Electrodes E25, E8, pick up the blinks
    # Electrodes E127, E126, pick up the saccades

    eog_channels = ["E25", "E8", "E126", "E127"]
    scores_by_channel = {}
    excluded_components = set()
    for ch in eog_channels:
        ica_indices, ica_scores = ica.find_bads_eog(
            raw_filt, ch_name=ch, threshold="auto"
        )
        scores_by_channel[ch] = ica_scores
        excluded_components.update(int(i) for i in ica_indices)

    ica.exclude = sorted(excluded_components)
    # ica.plot_overlay(raw, exclude=ica.exclude, picks="eeg")
    # if PLOT:
    #     ica.plot_scores(
    #         list(scores_by_channel.values()),
    #         exclude=ica.exclude,
    #         labels=list(scores_by_channel.keys()),
    #     )

    ica.apply(raw)
    return raw
