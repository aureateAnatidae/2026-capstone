"""Do listeners show an event-locked response to drum onsets, and when does it peak?

Events: prominent drum onsets of the 9 songs that have drum stems (`sandbox.audio.drum_onsets`:
kick and snare onsets, at least 0.35 s apart; strength = spectral flux at the onset).

EEG: the 12-song 125 Hz cache (`sandbox.preprocess.music_cache`), band-passed 1-10 Hz, epochs from
-0.4 to +0.8 s around each event. A spatial filter and a response template for listener i are
built from the OTHER 19 listeners' average response (all songs pooled), so listener i's data
never enter its own filter. A single-trial response is the matched-filter amplitude of the
listener's component against that template.

Tests (null = every song's event times circularly shifted by an independent random lag,
shared across listeners; this keeps the rhythm and removes only the alignment with the EEG):
  1. existence: mean response over listeners and events vs the shifted-event null, and how
     many listeners / songs respond;
  2. latency: the peak of the grand-average event-locked waveform, with a bootstrap interval
     over listeners (resolution is one sample, 8 ms);
  3. dose-response: event-level mean response vs hit strength, gap before the hit, and
     position in the song (multiple regression, within-song z-scores), and the same
     coefficients per listener.
Caveat: with a regular beat neighbouring responses overlap; the shifted null keeps this
overlap, but the dose-response is then not a pure single-event measure.

Run:  uv run python experiments/drum_onset_response/drum_onset_response.py [--plot]
Needs the cache: uv run python -m sandbox.preprocess.music_cache
Writes artifacts/results.txt (and artifacts/drum_onset_response.png with --plot) next to this file.
"""

import argparse

import numpy as np
from scipy import stats

from sandbox.paths import artifact_dir
from sandbox.audio import DRUM_SONGS, drum_onsets
from sandbox.preprocess.music_cache import FS, TRIM_END_S, TRIM_START_S, available_subjects, bandpass, load_song
from sandbox.visualization import PALETTE, label_axes, new_figure, save_figure

ARTIFACTS = artifact_dir(__file__)
BAND = (1, 10)
LAGS = np.arange(round(-0.4 * FS), round(0.8 * FS) + 1)
N_PERM = 3000
PEAK_WINDOW_S = (0.05, 0.40)  # where the post-onset peak is searched


def valid_events(times, strength, gap, t_samples):
    idx = np.round(times * FS).astype(int)
    lo = round(TRIM_START_S * FS) - LAGS[0]
    hi = t_samples - round(TRIM_END_S * FS) - 1 - LAGS[-1]
    ok = (idx >= lo) & (idx <= hi)
    return idx[ok], strength[ok], gap[ok], lo, hi


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def build(subjects):
    """Pass 1: leave-one-listener-out spatial filters and templates. Pass 2: continuous components."""
    n = len(subjects)
    ev, ev_sum, count = {}, np.zeros((n, 128, len(LAGS))), 0
    for num in DRUM_SONGS:
        x = bandpass(load_song(num, subjects), *BAND)
        idx, st, gp, lo, hi = valid_events(*drum_onsets(num), x.shape[2])
        ep = x[:, :, idx[:, None] + LAGS[None, :]]  # (n, 128, E, L)
        ev_sum += ep.sum(axis=2)
        count += len(idx)
        ev[num] = dict(idx=idx, strength=st, gap=gp, lo=lo, hi=hi, T=x.shape[2], dur=idx / FS)
    mean_resp = ev_sum / count  # (n, 128, L) per-listener mean response over all events
    filt, templ = [], []
    for i in range(n):
        others = np.delete(mean_resp, i, axis=0).mean(axis=0)
        u, s, vt = np.linalg.svd(others, full_matrices=False)
        tpl = s[0] * vt[0]
        sign = np.sign(tpl[np.abs(tpl).argmax()])  # sign convention: strongest deflection positive
        tpl = sign * tpl - (sign * tpl).mean()
        filt.append(sign * u[:, 0])
        templ.append(tpl / np.linalg.norm(tpl))
    filt, templ = np.array(filt), np.array(templ)
    for num in DRUM_SONGS:
        x = bandpass(load_song(num, subjects), *BAND)
        ev[num]["y"] = np.einsum("nc,nct->nt", filt, x)  # (n, T) component per listener
    return ev, templ


def responses(ev, templ, shifts=None):
    """Single-trial matched-filter responses per song: (n_listeners, n_events)."""
    out = {}
    for num in DRUM_SONGS:
        e = ev[num]
        idx = e["idx"]
        if shifts is not None:
            span = e["hi"] - e["lo"] + 1
            idx = e["lo"] + (idx - e["lo"] + shifts[num]) % span
        ep = e["y"][:, idx[:, None] + LAGS[None, :]]  # (n, E, L)
        ep = ep - ep.mean(axis=2, keepdims=True)
        out[num] = np.einsum("nel,nl->ne", ep, templ)
    return out


def covariates(e):
    return np.column_stack([zscore(e["strength"]), zscore(np.log(e["gap"])), zscore(e["dur"])])


def pooled_regression(r_by_song, ev):
    """Event-level mean response (over listeners) vs [strength, gap, position], z within song."""
    y = np.concatenate([zscore(r_by_song[num].mean(axis=0)) for num in DRUM_SONGS])
    x = np.vstack([covariates(ev[num]) for num in DRUM_SONGS])
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0][1:]


def listener_regression(r_by_song, ev, i):
    y = np.concatenate([zscore(r_by_song[num][i]) for num in DRUM_SONGS])
    x = np.vstack([covariates(ev[num]) for num in DRUM_SONGS])
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0][1:]


def waveform(ev, n, select=lambda e: np.ones(len(e["idx"]), bool)):
    """Per-listener mean event-locked component waveform over the selected events: (n, L)."""
    w, count = np.zeros((n, len(LAGS))), 0
    for num in DRUM_SONGS:
        e = ev[num]
        m = select(e)
        w += e["y"][:, e["idx"][m][:, None] + LAGS[None, :]].sum(axis=1)
        count += m.sum()
    return w / count


def peak_latency(waves, rng, n_boot=5000):
    """Peak of the grand-average waveform in PEAK_WINDOW_S, with a bootstrap over listeners."""
    t = LAGS / FS
    win = (t >= PEAK_WINDOW_S[0]) & (t <= PEAK_WINDOW_S[1])
    n = len(waves)
    grand = waves.mean(axis=0)
    k = grand[win].argmax()
    lat = t[win][k]
    boots = np.array([t[win][waves[rng.integers(0, n, n)].mean(axis=0)[win].argmax()] for _ in range(n_boot)])
    amp = waves[:, win][:, k]
    return lat, np.percentile(boots, [2.5, 97.5]), grand[win][k], (amp > 0).sum(), amp


class Report:
    """Print and keep every line, then write them to artifacts/results.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(text)

    def save(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "results.txt").write_text("\n".join(self.lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--plot", action="store_true", help="also save artifacts/drum_onset_response.png")
    args = ap.parse_args()
    out = Report()
    rng = np.random.default_rng(0)
    subjects = available_subjects()
    n = len(subjects)
    ev, templ = build(subjects)
    n_events = {num: len(ev[num]["idx"]) for num in DRUM_SONGS}
    out(f"{n} listeners; events per song (valid, drum songs only): {n_events}; total {sum(n_events.values())}")
    out(f"epoch window {LAGS[0] / FS:+.2f} to {LAGS[-1] / FS:+.2f} s; band {BAND[0]}-{BAND[1]} Hz; {args.n_perm} shift permutations\n")

    obs = responses(ev, templ)
    total = sum(n_events.values())
    group_obs = sum(r.sum() for r in obs.values()) / (n * total)
    per_listener = sum(r.sum(axis=1) for r in obs.values()) / total
    obs_coef = pooled_regression(obs, ev)

    def random_shifts():
        return {num: rng.integers(round(5 * FS), ev[num]["hi"] - ev[num]["lo"] + 1 - round(5 * FS)) for num in DRUM_SONGS}

    null_g, null_c = np.empty(args.n_perm), np.empty((args.n_perm, 3))
    for p in range(args.n_perm):
        r = responses(ev, templ, random_shifts())
        null_g[p] = sum(v.sum() for v in r.values()) / (n * total)
        null_c[p] = pooled_regression(r, ev)

    out("=== 1. is there an event-locked response? (matched-filter amplitude, mean over listeners and events) ===")
    out(f"observed {group_obs:.4f} | shifted-event null mean {null_g.mean():.4f}, 95% {np.quantile(null_g, 0.95):.4f}, 99% {np.quantile(null_g, 0.99):.4f} | one-sided p = {(1 + (null_g >= group_obs).sum()) / (1 + args.n_perm):.4f}")
    out(f"listeners with a positive mean response: {(per_listener > 0).sum()}/{n}; t-test across listeners p = {stats.ttest_1samp(per_listener, 0, alternative='greater').pvalue:.4f}")
    out("per song (mean response over listeners and events; * = more than 95% of the shifted-event null for that song is below it):")
    song_null = {num: [] for num in DRUM_SONGS}
    for _ in range(500):
        r = responses(ev, templ, random_shifts())
        for num in DRUM_SONGS:
            song_null[num].append(r[num].mean())
    parts = []
    for num in DRUM_SONGS:
        o = obs[num].mean()
        pv = (1 + (np.array(song_null[num]) >= o).sum()) / 501
        parts.append(f"{num}:{o:+.3f}{'*' if pv < 0.05 else ''}")
    out("  " + "  ".join(parts))

    out("\n=== 2. when does the response peak? (grand-average event-locked component) ===")
    lat, ci, amp_peak, n_pos, amps = peak_latency(waveform(ev, n), np.random.default_rng(1))
    out(f"peak latency {1000 * lat:.0f} ms after the drum onset (95% bootstrap interval over listeners {1000 * ci[0]:.0f}-{1000 * ci[1]:.0f} ms; "
        f"search window {1000 * PEAK_WINDOW_S[0]:.0f}-{1000 * PEAK_WINDOW_S[1]:.0f} ms, resolution {1000 / FS:.0f} ms)")
    out(f"amplitude at the peak {amp_peak:+.3f} a.u.; listeners with a positive amplitude at that latency: {n_pos}/{n}; t-test across listeners p = {stats.ttest_1samp(amps, 0, alternative='greater').pvalue:.4f}")

    out("\n=== 3. dose-response and position (event-level mean response, z within song) ===")
    labels = ["hit strength", "gap before the hit (log)", "position in song"]
    pv = (1 + (np.abs(null_c) >= np.abs(obs_coef)).sum(axis=0)) / (1 + args.n_perm)
    lc = np.array([listener_regression(obs, ev, i) for i in range(n)])
    cor = np.corrcoef(np.vstack([np.concatenate([covariates(ev[num])[:, k] for num in DRUM_SONGS]) for k in range(3)]))
    out(f"  {'':<26}{'pooled coef (shift-null p)':<30}{'per-listener mean +- SE (t-test p)'}")
    for k, lab in enumerate(labels):
        m, se = lc[:, k].mean(), lc[:, k].std(ddof=1) / np.sqrt(n)
        out(f"  {lab:<26}{obs_coef[k]:+.3f} ({pv[k]:.4f}){'':<14}{m:+.3f} +- {se:.3f} ({stats.ttest_1samp(lc[:, k], 0).pvalue:.3f})")
    out(f"  correlation between the three covariates: strength-gap {cor[0, 1]:+.2f}, strength-position {cor[0, 2]:+.2f}, gap-position {cor[1, 2]:+.2f}")
    per_song = [np.corrcoef(covariates(ev[num])[:, 0], zscore(obs[num].mean(axis=0)))[0, 1] for num in DRUM_SONGS]
    out(f"  per-song correlation of response with hit strength: {np.round(per_song, 2).tolist()} ({sum(c > 0 for c in per_song)}/9 positive)")

    out.save()
    print(f"\nsaved {ARTIFACTS / 'results.txt'}")
    if args.plot:
        print(f"saved {plot(ev, n)}")


def plot(ev, n):
    t = LAGS / FS

    def terciles(key):
        waves = []
        for q in range(3):
            def sel(e, q=q):
                lo, hi = np.quantile(e[key], [1 / 3, 2 / 3])
                return (e[key] <= lo) if q == 0 else ((e[key] > lo) & (e[key] <= hi) if q == 1 else e[key] > hi)
            waves.append(waveform(ev, n, sel))
        return waves

    panels = [
        ("All events (mean of listeners, 95% CI)", [waveform(ev, n)], ["all events"]),
        ("By hit strength (terciles within song)", terciles("strength"), ["weak", "medium", "strong"]),
        ("By position in the song (terciles)", terciles("dur"), ["early", "middle", "late"]),
    ]
    fig, axes = new_figure(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, (title, waves, names) in zip(axes[0], panels):
        for k, (w, name) in enumerate(zip(waves, names)):
            m, se = w.mean(axis=0), w.std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(t, m - 1.96 * se, m + 1.96 * se, color=PALETTE[k], alpha=0.15, lw=0)
            ax.plot(t, m, color=PALETTE[k], lw=2, label=name)
        ax.axvline(0, color="#52514e", lw=0.8, alpha=0.6)
        ax.axhline(0, color="#52514e", lw=0.5)
        label_axes(ax, "time from drum onset (s)", title=title)
        ax.legend(frameon=False, fontsize=8)
    label_axes(axes[0, 0], ylabel="event-locked component (a.u.)")
    fig.tight_layout()
    return save_figure(fig, ARTIFACTS / "drum_onset_response.png")


if __name__ == "__main__":
    main()
