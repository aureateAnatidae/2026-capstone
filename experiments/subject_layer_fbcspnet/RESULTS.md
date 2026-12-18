# One network with a per-subject layer, against per-listener FBCSP

Question: can a single ShallowFBCSPNet-like network with a subject layer in front replace the 20
per-listener FBCSP + SVM models (12-way song identification from 1 s windows at 125 Hz, 20 listeners)?
The network is `sandbox.train.subject_fbcsp.SubjectFBCSPNet`: band-passed windows (9 bands, 4-40 Hz) ->
subject layer -> per-band spatial filters -> log mean square -> standardise -> linear head.

All numbers are the mean over listeners of each listener's test accuracy (chance 1/12 = 0.083), one seed (0),
one run per cell. Per-listener references come from `experiments/per_listener_12way` (same listeners and test
windows, values rounded to two decimals): FBCSP + SVM and logistic regression (LR) on log band power.
Differences are paired over the 20 listeners (Wilcoxon signed-rank).

Training size differs on the random split: the networks train on 80% of each listener's 70% (about 750 of 941
windows; the rest is validation for early stopping), whereas the per-listener references trained on all 941.
The earlier run's random split with 826 training windows scored 0.943 (FBCSP) and 0.905 (LR) against 0.947 and
0.915 at 941, so this costs the references 0.4 to 1 point, far less than the 7-9 point gap below. On the
temporal split the training windows are the same for networks and references.

Splits: **temporal** = train on the first part of each recording, validate on the block before the test
part, test on the last 20% after a gap (leak-free between neighbouring windows); **random** = each listener's
random 70/30 windows (the GuessTheMusic paper's protocol, leaky), validation = a random 20% of the training
windows. Everything fitted from data (CSP filters, alignment whitening, heads, networks) uses training
windows only.

## 20 listeners, networks trained from random initialisation (converged, early stopping on validation loss)

| Network | Temporal split | vs per-listener FBCSP + SVM (0.764) | Random split | vs per-listener FBCSP + SVM (0.947) |
|---|---|---|---|---|
| no subject layer | 0.459 (72 epochs) | -0.305, p < 0.001 | not run | |
| low-rank subject layer (rank 16 + diagonal) | **0.745** (108 epochs) | -0.019, p = 0.39 | **0.873** (139 epochs) | -0.074, p = 0.006 |
| full 128x128 matrix per subject | 0.721 (69 epochs) | -0.043, p = 0.20 | 0.862 (89 epochs) | -0.085, p = 0.004 |

Against per-listener LR on band power (0.714 temporal, 0.916 random): low-rank +0.032 (p = 0.37) and full
+0.008 (p = 0.99) on the temporal split; low-rank -0.043 (p = 0.003) and full -0.053 (p = 0.002) on the random split.

Reading:
- A trainable subject layer is what matters: 0.459 -> 0.745 on the temporal split.
- On the leak-free split a single network with a low-rank layer is not detectably different from the 20
  per-listener FBCSP + SVM models (p = 0.39; 20 listeners, one seed: that is "no detectable difference", not
  "equivalent"). Low-rank and full layers are within noise of each other.
- On the leaky split the per-listener models gain more (0.764 -> 0.947) than the networks (0.745 -> 0.873), and
  the networks are clearly worse there (their smaller training set accounts for about 1 point at most). The
  training loss reaches 0.01 while the validation loss stalls near 0.38, so the networks fit their training
  windows; why the gap to the per-listener models is larger on this split than on the leak-free one is not
  explained by these runs.
- The 80-epoch cap of the first runs was not the cause: converged runs moved the low-rank random-split result
  only from 0.851 to 0.873 and the full-matrix one from 0.857 to 0.862.

## 4-listener pilot (listeners 1-4, temporal split, matched learning rate 1e-3, up to 120 epochs)

| Subject layer | random init | pooled CSP init | CSP fitted after alignment |
|---|---|---|---|
| none | 0.656 | 0.573 | |
| low-rank + diagonal | 0.805 | 0.730 | |
| full matrix (identity start) | 0.789 | 0.764 | |
| full matrix (alignment start), trained | | | 0.717 |
| alignment held fixed | | | 0.529 |

References on the same 4 listeners: pooled FBCSP LR 0.461 / SVM 0.623; pooled after alignment LR 0.454 /
SVM 0.648; per-listener FBCSP LR 0.776 / SVM 0.790; per-listener spatial filters with one shared head 0.738.
The frozen initialisations reproduce these baselines (0.461, 0.454, 0.777), and `check_init.py` shows the
network reproduces a fitted CSP + logistic regression to 8.6e-6 in the logits.

- CSP initialisation did not beat random initialisation under a matched budget; fixed alignment gave nothing.
- A prediction made beforehand, that only a layer holding per-listener spatial filters would approach the
  per-listener models, was partly wrong: the low-rank layer already does.

### Frozen versus trainable subject layer (same 4 listeners, temporal split, lr 1e-3, up to 120 epochs)

The subject layer starts as A_s = I + pinv(W)(F_s - W), so that the pooled CSP filters W times A_s equal
listener s's own CSP filters F_s (the network then starts as per-listener FBCSP with a shared head: 0.677 in
both arms, as in the earlier per-listener-filters arm). Only the subject layer differs:

| Subject layer | start -> test |
|---|---|
| frozen at the per-listener map (shared filters and head trained) | 0.677 -> 0.716 |
| trainable from the per-listener map | 0.677 -> 0.761 |

Trainable is at least as good for each of the 4 listeners. Starting from the per-listener map is no better than
starting from the identity (0.764), and frozen alignment (0.529) was a poor transform, not a general failure of
frozen layers. One seed, 4 listeners.

## Calibrating a held-out listener (pilot; `stage3_scale.py --exclude`, `stage4_calibrate.py`, `stage4_summary.py`)

Listeners 2, 7, 12 and 17 (every fifth, chosen before any result) were held out entirely. The base network (low-rank
layer, random initialisation, temporal split) was trained on the other 16 listeners: test accuracy 0.740 on those
16 (the 20-listener network scored 0.745). A held-out listener's own layer starts at the identity.
Calibration fits only that listener's layer (gain, U, V: 4,224 parameters; "layer + head" also fits the head) with
the shared network frozen, on n labelled windows per song drawn from the earlier part of their recordings (the
temporal split's training part), split 80/20 into fit and early-stopping windows so that every labelled window counts
toward the budget; two random draws per size (one for "all"). Test = the listener's last 20% after a gap.

Recipe: AdamW, learning rate 3e-3, weight decay 1e-4, up to **600 optimisation steps at every size** (batch
min(64, fit windows), validation loss checked every 10 steps, patience 8 checks, best state restored), fixed
beforehand. The first version of this pilot used up to 60 *epochs*, which is only one step per epoch below 128 fit
windows (at most 60 steps at 10 windows per song, against about 600 at "all"): that confounded the comparison with
the baselines, which are fitted to convergence, and its conclusion ("no data-efficiency gain") is withdrawn.

Mean over the four listeners (chance 0.083):

| Labelled per song | layer | layer + head | layer, first recipe | band-power LR (same windows) | FBCSP + SVM (same windows) |
|---|---|---|---|---|---|
| none, identity layer | 0.072 | | | | |
| none, mean of the 16 trained layers | 0.085 | | | | |
| 5 | 0.237 | 0.254 | 0.169 | 0.313 | |
| 10 | 0.350 | 0.382 | 0.197 | 0.355 | 0.491 |
| 20 | 0.459 | 0.507 | 0.303 | 0.429 | |
| 40 | 0.565 | 0.600 | 0.459 | 0.503 | 0.688 |
| all (826 windows, about 69 per song) | 0.604 | 0.627 | 0.608 | 0.574 | |

Per listener (2, 7, 12, 17), layer only: 10 per song 0.29 0.50 0.46 0.15; 40 per song 0.46 0.58 0.87 0.34; all 0.59
0.60 0.86 0.37. Band-power LR: 10 per song 0.34 0.58 0.31 0.19; 40 per song 0.50 0.66 0.53 0.33. FBCSP + SVM from
scratch: 10 per song 0.46 0.42 0.62 0.46; 40 per song 0.57 0.56 0.83 0.80. References with these listeners in
training (all windows): the 20-listener network 0.748, per-listener FBCSP + SVM 0.690, per-listener LR 0.625.

- Zero-shot is at chance with either layer (0.072 identity; 0.085 for the mean of the 16 trained listeners' layers).
  Zero-shot at chance is consistent with every held-out evaluation in this project.
- Against band-power LR on the same windows the calibrated layer is below it at 5 per song, level at 10 and above
  on average at 20 or more (0.459 vs 0.429, 0.565 vs 0.503, 0.604 vs 0.574), but this comes from listener 12
  (0.68 vs 0.40 at 20 per song, 0.87 vs 0.53 at 40): per listener the layer beats LR for 1 of 4 listeners at 5, 10 and
  20 per song and for 2 of 4 at 40 and "all".
- Per-listener FBCSP + SVM trained from scratch is stronger on the mean at 10 and 40 per song (0.491 and 0.688
  against 0.350 and 0.565); the calibrated layer is above it only for listener 12 at 40 (0.87 vs 0.83) and far
  below for listener 17 (0.34 vs 0.80). FBCSP + SVM from scratch on 40 windows per song (480 windows) matches the
  same model on all 826 windows (0.688 vs 0.690): this is the bar a subject-aware method has to clear.
  **Superseded for this recipe:** the recipe above (learning rate 3e-3, at most 600 steps) is under-optimised; with
  the learning rate chosen on the early-stopping windows the calibrated layer is level with FBCSP + SVM (see
  "Calibration with a tuned learning rate, and regularisation" below).
- Listeners differ a lot: listener 12 calibrates very well, listener 17 poorly (0.37 with all its windows). This is
  not explained by these runs.
- Even with all of a held-out listener's training windows the calibrated network (0.60-0.63) is below the network
  trained jointly with that listener (0.748).
- Scored against the criteria written down before the run: numerical divergence cannot show up by design (early
  stopping restores the best state, which includes the start), so it is untested; zero-shot at or below chance:
  yes; no gain over from-scratch baselines: it holds against FBCSP + SVM on the mean, and against LR at 10 or fewer
  windows per song, but not against LR on the mean at 20 or more windows per song (one listener drives that).
- Limits: four listeners, one base model (16 training listeners is a single data point; nothing here answers how
  many listeners would be enough), one seed, two draws; the 600-step cap binds at 40 or more windows per song (the best
  step is at or near the last), so larger sizes may be undertrained; the calibration settings were fixed, not tuned;
  the early-stopping windows are tiny at small n; the FBCSP + SVM baseline was run only at 10 and 40 per song with one
  draw (from the first run, same listeners, sizes and draw); the band-power LR here uses 9-band log power of the
  band-passed windows (1,152 features); the held-out listeners were chosen by a fixed rule before any result.

## Calibration with a tuned learning rate, and regularisation (`experiments/calibration_regularised`)

Question: does the calibrated network improve faster with labelled windows than the per-listener pipeline (for a
held-out listener, "identify the listener, then FBCSP" reduces to a FBCSP + SVM fitted on the same labelled windows)?
Same base network, held-out listeners (2, 7, 12, 17), sizes (5, 10, 20, 40 per song) and labelled windows as above
(draws 0-2 use the pilot's seeds); 3 draws per cell, 48 cells; FBCSP + SVM and band-power LR refitted on every cell.
The arms and the rule that picks the learning rate are written in `calibrate_regularised.py`; nothing is chosen on the
test windows. Mean over the 4 listeners (per-listener mean over draws), chance 0.083:

| Labelled per song | 5 | 10 | 20 | 40 | gain 5 -> 40 |
|---|---|---|---|---|---|
| FBCSP + SVM from scratch | 0.327 | 0.487 | 0.612 | 0.682 | +0.355 |
| band-power LR from scratch | 0.311 | 0.357 | 0.433 | 0.507 | +0.196 |
| network, the recipe above (3e-3, 600 steps) | 0.245 | 0.342 | 0.467 | 0.570 | +0.325 |
| network, learning rate chosen on the early-stopping windows | 0.337 | 0.518 | 0.643 | 0.684 | +0.347 |
| + weight decay 0.1, dropout 0.2 and crops | 0.243 | 0.401 | 0.479 | 0.533 | +0.291 |

- The recipe above reproduces the pilot (0.342 and 0.570 at 10 and 40 per song against 0.350 and 0.565) and its step
  budget bound in 52% of the cells. Scanning the learning rate (3e-3, 1e-2, 3e-2, 1e-1; budget 3000 steps) and keeping
  the one with the lowest early-stopping loss (chosen 7, 17, 15 and 9 times of 48) gives +0.09, +0.18, +0.18 and
  +0.11 over it at 5, 10, 20 and 40 per song.
- Against FBCSP + SVM the tuned network is +0.011, +0.030, +0.031 and +0.003 (ahead for 2, 3, 3 and 2 of 4
  listeners). With 4 listeners and 3 draws that is parity, not an advantage, and it does not improve faster: the gain
  from 5 to 40 windows per song is +0.347 against +0.355.
- It depends on the listener. At 40 per song, tuned network against FBCSP + SVM: listener 7 0.71 vs 0.55, listener 12
  0.93 vs 0.82, listener 2 0.56 vs 0.59, listener 17 0.53 vs 0.77 (listener 17 is behind at every size).
- Each regulariser, added at the chosen learning rate, lowered the mean accuracy at every size, and at no size did
  more than 2 of the 4 listeners improve (weight decay 0.1: -0.04 to -0.09; dropout 0.2: -0.03 to -0.11; crops of
  0.6-1.0 s inside each window: -0.01 to -0.06; all three: -0.09 to -0.16). Weight decay, dropout and all three
  stopped much earlier: the median step of the best validation loss was 370, 340 and 210, against 1,435 for the tuned
  arm without them (crops: 735). Their strengths were fixed beforehand, not tuned, and why they hurt was not
  investigated.
- Limits: 4 held-out listeners from one base network, 3 draws, one seed. The design changed after one timing cell
  (listener 12, 10 per song, draw 0): a first grid of weight decays {1, 10} at learning rate 3e-3 collapsed the layer
  to the identity and was replaced by the learning-rate scan and the gentler decay above; the other cells were never
  run with it. The base network itself was not regularised (its training loss is 0.06 against 0.56 on validation at
  the best epoch), which is the remaining untried place.

## What the calibrated network depends on (`stage5_interpret.py`, shown in the results notebook)

For the four held-out listeners, permutation importance on their temporal-split test windows (the signal of a band,
or of an electrode, is replaced by that of another test window of the same listener; importance = increase of the
cross-entropy loss; 20 shuffles per band, 8 per electrode), for the network calibrated on 10 and 40 windows per
song and on all windows, and for the 20-listener network trained with the listener (a reference with different
shared filters). Small results files are tracked in `results/` (`interp_h<listener>.npz`,
`calibration_curves.json`).

- Bands: for listeners 7, 12 and 17 the strongest bands are 32-36 or 36-40 Hz (listener 12: 36-40 Hz, 0.46 against at
  most 0.21 for any other band, at every calibration size); listener 2 has alpha (8-12 Hz) first. For listeners 2,
  7 and 12 every band matters; for listener 17 (all windows) 16-24 Hz hardly do.
- Electrodes: the strongest electrodes are listener-specific (maps unrelated across listeners: Spearman -0.21 to 0.11)
  and for listeners 12 and 17 on the face: E25 (one of the pipeline's eye-artifact electrodes), E17 (at the nasion) and
  E1. Importance is spread over most electrodes (101-128 of 128 raise the loss in at least 7 of 8 shuffles), with the
  top five holding 14-26% of the total for listeners 2, 7 and 17 and 45% for listener 12 (93% in the jointly trained
  network of listener 12). Whether this is residual eye or facial-muscle activity or electrode contact was not tested.
- Change with calibration: where the network depends does not change much; the map for 40 windows per song correlates
  with the all-windows map at 0.57-0.90 (6-8 of the top 10 electrodes shared; band ranking 0.53-0.87), the strongest
  electrode is the same at every size for listeners 2, 7 and 12, and what grows with more windows is the strength of
  the dependence. With 10 windows per song the maps are less settled (0.25-0.72). Against the jointly trained network
  7 of the top 10 electrodes are shared for every listener (rank correlation over all electrodes 0.32-0.66).
- Limits: one base network, one calibration subset per size, few shuffles; importance measures what the network
  depends on, not what the brain does; consistent with the network recognising recordings, not with tracking the music.

## Inference cost (listener 1, per 1,000 windows, one thread, with another job running)

Band-pass into 9 bands 2.73 s (needed by both); apply 9 fitted CSPs 0.61 s; network forward 0.20 s (no
subject layer), 0.57 s (low-rank), 0.79 s (full). Classifying is not faster with the network; the cost of CSP
is fitting it and the band-pass, and the network's training (25-35 min for 20 listeners) is not faster either.

## Limits

- One seed per cell; 20 listeners. More seeds would be needed for the claim that the low-rank network
  matches per-listener FBCSP.
- The network is told which listener a window comes from. Without that, put a listener-identification stage
  in front (99.9% accurate on the temporal split in `experiments/pooled_two_stage`).
- Each listener has their own subject-layer parameters: a new listener needs labelled windows to fit theirs.
- The temporal split removes leakage between neighbouring windows, but every model here can still use the
  recording signature (each song is one recording per listener); none of these results says the EEG tracks the music.
- Per-listener references are rounded to two decimals, and were produced by earlier code (the 4-listener check
  reproduced the FBCSP + SVM values of listeners 1-4 exactly).

## Reproduce

```
python experiments/subject_layer_fbcspnet/stage1_baselines.py --listeners 1 2 3 4   # CSP fits, baselines
python experiments/subject_layer_fbcspnet/check_init.py                              # exactness of the initialisation
python experiments/subject_layer_fbcspnet/stage2_network.py --listeners 1 2 3 4      # the 4-listener grid
python experiments/subject_layer_fbcspnet/scale_data.py                              # 7.7 GB float16 memmap of 20 listeners
python experiments/subject_layer_fbcspnet/stage3_scale.py --arm random-lowrank --split temporal --epochs 200 --threads 3
python experiments/subject_layer_fbcspnet/compare.py --split temporal                # paired tests
```
Run one training process at a time with a few threads (`nice -n 19`): several at once overloaded the machine.
`stage3_scale.py` writes a checkpoint and a per-epoch CSV, and `--resume` continues a run.
