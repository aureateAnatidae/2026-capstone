from braindecode.datautil import infer_signal_properties
from braindecode.models import ShallowFBCSPNet

# Braindecode sizes the temporal kernels in samples, with defaults (25 / 75 / 15) chosen
# for 250 Hz. The pipeline resamples every recording to 125 Hz (LoadMUSIN_G's default), so
# the kernels are given here as durations and converted, which keeps the same time scales.
SFREQ = 125  # Hz, must match the sampling rate of the windows
FILTER_TIME_MS = 100  # temporal convolution kernel
POOL_TIME_MS = 300  # averaging window of the band-power estimate
POOL_STRIDE_MS = 60  # step between band-power estimates


def _samples(ms: float, sfreq: float = SFREQ) -> int:
    return max(1, round(ms * sfreq / 1000))


def shallow_fbcsp_model(X, y, sfreq: float = SFREQ):
    """Shallow ConvNet (Schirrmeister et al., 2017), the filter-bank-CSP-style network.

    Temporal convolution -> spatial convolution over all channels -> square -> average
    pool -> log: it computes log band power inside the network from the raw window.
    """
    sig_props = infer_signal_properties(X, y, mode="classification")

    return ShallowFBCSPNet(
        n_chans=sig_props["n_chans"],
        n_outputs=sig_props["n_outputs"],
        n_times=sig_props["n_times"],
        n_filters_time=40,
        filter_time_length=_samples(FILTER_TIME_MS, sfreq),
        n_filters_spat=40,
        pool_time_length=_samples(POOL_TIME_MS, sfreq),
        pool_time_stride=_samples(POOL_STRIDE_MS, sfreq),
        final_conv_length="auto",
        drop_prob=0.5,
    )
