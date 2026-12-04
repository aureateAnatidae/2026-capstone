import numpy as np
from matplotlib import pyplot as plt


def plot_preprocessing_comparison(
    raw_before, raw_after, n_chans=32, window_s=(0, 100), title=None
):
    """
    Plot a recording before and after preprocessing.

    Top: a few channels over time, on the original recording's time axis, so the
    cropped silence and the filtering are both visible.
    Bottom: power spectral density of both, averaged over channels.
    """
    # Channels present in both (Cz is flat and dropped by preprocessing); evenly spread across the montage
    common = [ch for ch in raw_after.ch_names if ch in raw_before.ch_names]
    picks = [common[i] for i in np.linspace(0, len(common) - 1, n_chans, dtype=int)]

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    ax_before = fig.add_subplot(gs[0, 0])
    ax_after = fig.add_subplot(gs[0, 1], sharey=ax_before)
    ax_psd = fig.add_subplot(gs[1, :])

    # Unfiltered data carries large per-channel DC offsets; remove each channel's mean
    # within the window for display so the traces can be stacked on a common scale.
    traces = {}
    for label, raw in [("Before", raw_before), ("After", raw_after)]:
        t = (
            raw.times + raw.first_time - raw_before.first_time
        )  # crop shifts `first_time`
        mask = (t >= window_s[0]) & (t <= window_s[1])
        data = raw.copy().pick(picks).get_data()[:, mask] * 1e6  # volts -> microvolts
        traces[label] = (t[mask], data - data.mean(axis=1, keepdims=True))
    spread = 4 * np.std(traces["After"][1])  # same vertical spacing in both panels

    for ax, label in [(ax_before, "Before"), (ax_after, "After")]:
        t, data = traces[label]
        for k, y in enumerate(data):
            ax.plot(t, y - k * spread, lw=0.6)
        ax.set_yticks([-k * spread for k in range(len(picks))], picks)
        ax.set_xlim(window_s)
        ax.set_xlabel("Time in original recording (s)")
        ax.set_title(label)
    ax_before.set_ylabel("Amplitude (mean-removed, offset, µV)")

    for raw, label in [(raw_before, "Before"), (raw_after, "After")]:
        psd = raw.compute_psd(fmax=raw.info["sfreq"] / 2, picks=common, verbose=False)
        freqs = psd.freqs
        power = 10 * np.log10(psd.get_data() * 1e12)  # V^2/Hz -> dB re 1 µV^2/Hz
        ax_psd.plot(freqs, power.mean(axis=0), label=label)
        ax_psd.fill_between(
            freqs,
            np.percentile(power, 10, axis=0),
            np.percentile(power, 90, axis=0),
            alpha=0.15,
        )
    ax_psd.axvline(0.1, color="gray", ls=":", lw=1)
    ax_psd.axvline(60, color="gray", ls=":", lw=1)
    ax_psd.set_xscale("log")
    ax_psd.set_xlim(0.1 / 2, None)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Power (dB re 1 µV²/Hz)")
    ax_psd.set_title(
        "PSD: mean over channels, shaded 10th-90th percentile; dotted lines = 0.1 and 60 Hz filter edges"
    )
    ax_psd.legend()
    ax_psd.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    return fig
