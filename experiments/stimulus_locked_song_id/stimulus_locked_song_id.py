"""Cross-listener, stimulus-locked song identification (a test that a recording signature cannot pass).

A held-out listener's EEG segment from an unknown song is compared with what the other 19 listeners
produced to each of the 12 candidate songs at the same time since song onset. If the segment is
most similar to the template of the song it came from, the EEG of different people shares a
stimulus-locked response. Nothing from the held-out listener is used to build filters or templates,
so there is no recording signature to find: only a response shared across people can work.

  1. 1-10 Hz band-pass of the 125 Hz music cache (per-listener, per-channel z-scored recordings),
     first 5 s and last 2 s dropped, all songs cut to the shortest one (93 s).
  2. Correlated component analysis (CorrCA; Dmochowski et al. 2012; Parra et al. 2018) fitted on the
     other 19 listeners and all 12 songs: spatial filters maximising the covariance between listeners
     relative to the covariance within listeners (within-covariance shrunk 10% to the identity).
     The top K=3 components are used.
  3. Template of song c = mean over the 19 listeners of their K-component response to song c.
  4. A trial is a segment of T seconds of the held-out listener's response to song k, at a known time
     since onset (non-overlapping segments of the common 93 s). Score of candidate c = Pearson
     correlation between the segment and the template of c over that same time span, averaged over
     the K components. Prediction = best score; chance = 1/12.
  5. Control: the same trials with every candidate's template taken from a different, randomly chosen
     time span (at least 10 s away from the trial's). A song-specific but not time-locked
     similarity (a stationary spectral shape) would survive this; a stimulus-locked response would not.

Accuracy is computed per held-out listener (20 of them) and tested against chance across listeners.

Run:  uv run python experiments/stimulus_locked_song_id/stimulus_locked_song_id.py
Needs the 125 Hz cache: uv run python -m sandbox.preprocess.music_cache
Writes artifacts/results.txt next to this file.
"""

import mne
import numpy as np
from scipy import linalg, stats

from sandbox.paths import artifact_dir
from sandbox.preprocess.music_cache import FS, N_SUBJECTS, SONGS, TRIM_END_S, TRIM_START_S, bandpass, load_song

ARTIFACTS = artifact_dir(__file__)
BAND = (1.0, 10.0)
K = 3  # CorrCA components used
SHRINK = 0.1
SEGMENT_S = [5, 10, 20, 30, 60]
MIN_SHIFT_S = 10.0
CHANCE = 1 / len(SONGS)


def load_all():
    """(songs, listeners, channels, samples): band-passed, edges dropped, cut to the shortest song."""
    start, end = round(TRIM_START_S * FS), round(TRIM_END_S * FS)
    data = [bandpass(load_song(n), *BAND)[:, :, start:-end] for n in SONGS]
    n = min(d.shape[2] for d in data)
    return np.stack([d[:, :, :n] for d in data]).astype(np.float32)


def corrca(X, held_out, k=K):
    """Top-k CorrCA filters (channels, k) and their eigenvalues, from all listeners but `held_out`."""
    keep = [i for i in range(X.shape[1]) if i != held_out]
    n_ch, n_t = X.shape[2], X.shape[3]
    within, between = np.zeros((n_ch, n_ch)), np.zeros((n_ch, n_ch))
    for song in X:
        xs = song[keep].astype(np.float64)
        xs -= xs.mean(axis=-1, keepdims=True)
        w = sum(x @ x.T for x in xs) / n_t
        total = xs.sum(axis=0)
        within += w
        between += total @ total.T / n_t - w  # sum of cross-covariances between different listeners
    between = (between + between.T) / 2
    reg = (1 - SHRINK) * within + SHRINK * np.trace(within) / n_ch * np.eye(n_ch)
    vals, vecs = linalg.eigh(between, reg)
    top = np.argsort(vals)[::-1][:k]
    return vecs[:, top], vals[top]


def mean_corr(z, m):
    """Pearson correlation of each row of z with the same row of m, averaged: (K, n) x (K, n) -> float."""
    z, m = z - z.mean(axis=1, keepdims=True), m - m.mean(axis=1, keepdims=True)
    return float(np.mean((z * m).sum(axis=1) / np.sqrt((z * z).sum(axis=1) * (m * m).sum(axis=1))))


def held_out_listener(X, listener, rng):
    """Per segment length: accuracy, control accuracy, mean score of true / other candidates, per-song accuracy."""
    W, _ = corrca(X, listener)
    Z = np.einsum("ck,slct->slkt", W, X.astype(np.float64))  # (songs, listeners, K, samples)
    templates = Z[:, [i for i in range(X.shape[1]) if i != listener]].mean(axis=1)  # (songs, K, samples)
    n_t = X.shape[3]
    result = {}
    for seconds in SEGMENT_S:
        n = round(seconds * FS)
        hits, ctrl_hits, true_r, other_r, by_song = [], [], [], [], np.zeros((len(SONGS), 2))
        confusion = np.zeros((len(SONGS), len(SONGS)), int)  # true song x predicted song
        for a in range(0, n_t - n + 1, n):
            for k in range(len(SONGS)):
                z = Z[k, listener][:, a : a + n]
                scores = np.array([mean_corr(z, templates[c][:, a : a + n]) for c in range(len(SONGS))])
                hits.append(scores.argmax() == k)
                by_song[k] += [scores.argmax() == k, 1]
                confusion[k, scores.argmax()] += 1
                true_r.append(scores[k])
                other_r.append(np.delete(scores, k).mean())
                starts = np.flatnonzero(np.abs(np.arange(n_t - n + 1) - a) >= round(MIN_SHIFT_S * FS))
                if len(starts):
                    b = starts[rng.integers(len(starts))]
                    shifted = np.array([mean_corr(z, templates[c][:, b : b + n]) for c in range(len(SONGS))])
                    ctrl_hits.append(shifted.argmax() == k)
        result[seconds] = dict(
            n=len(hits), acc=np.mean(hits), ctrl=np.mean(ctrl_hits) if ctrl_hits else np.nan,
            true_r=np.mean(true_r), other_r=np.mean(other_r), by_song=by_song, confusion=confusion,
        )
    return result


def main():
    mne.set_log_level("ERROR")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(text)

    X = load_all()
    rng = np.random.default_rng(0)
    out(f"{X.shape[1]} listeners, {X.shape[0]} songs, {X.shape[2]} channels, {X.shape[3] / FS:.0f} s common length; band {BAND[0]:g}-{BAND[1]:g} Hz; K={K} CorrCA components; chance {CHANCE:.3f}\n")
    res = [held_out_listener(X, i, rng) for i in range(X.shape[1])]
    out(" T (s)  trials/listener   accuracy (mean +- sd over listeners)   listeners above chance   Wilcoxon p   misaligned-template control   mean r true / other candidates")
    for s in SEGMENT_S:
        acc = np.array([r[s]["acc"] for r in res])
        ctrl = np.array([r[s]["ctrl"] for r in res])
        p = stats.wilcoxon(acc - CHANCE, alternative="greater").pvalue
        out(
            f"{s:>5}{res[0][s]['n']:>17}{acc.mean():>16.3f} +- {acc.std(ddof=1):.3f}{(acc > CHANCE).sum():>22}/{len(acc)}{p:>14.4f}"
            f"{np.nanmean(ctrl):>20.3f}{'':>9}{np.mean([r[s]['true_r'] for r in res]):+.4f} / {np.mean([r[s]['other_r'] for r in res]):+.4f}"
        )
    s = 30
    per_song = sum(r[s]["by_song"] for r in res)
    out(f"\nper-song accuracy at {s} s (all listeners): " + ", ".join(f"{num}: {h / n:.2f}" for num, (h, n) in zip(SONGS, per_song)))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
