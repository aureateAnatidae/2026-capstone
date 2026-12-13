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

## Calibrating a held-out listener (pilot; `stage3_scale.py --exclude`, `stage4_calibrate.py`)

Listeners 2, 7, 12 and 17 (every fifth, chosen before any result) were held out entirely. The base network (low-rank
layer, random initialisation, temporal split) was trained on the other 16 listeners: test accuracy 0.740 on those
16 (the 20-listener network scored 0.745). A held-out listener's own layer starts at the identity (zero-shot).
Calibration fits only that listener's layer (gain, U, V: 4,224 parameters; "layer + head" also fits the head) with
the shared network frozen, on n labelled windows per song drawn from the earlier part of their recordings (the
temporal split's training part), split 80/20 into fit and early-stopping windows so that every labelled window counts
toward the budget; three random draws per size (one for "all"). Learning rate 3e-3, weight decay 1e-4, at most 60
epochs, patience 8: fixed beforehand, not tuned. Test = the listener's last 20% after a gap. Mean over the four
listeners (chance 0.083):

| Labelled per song | layer | layer + head | band-power LR (same windows) | FBCSP + SVM (same windows) |
|---|---|---|---|---|
| none (identity layer) | 0.072 | | | |
| 5 | 0.169 | 0.197 | 0.311 | |
| 10 | 0.197 | 0.243 | 0.357 | 0.491 |
| 20 | 0.303 | 0.341 | 0.433 | |
| 40 | 0.459 | 0.501 | 0.507 | 0.688 |
| all (826 windows, about 69 per song) | 0.608 | 0.625 | 0.574 | |

Per listener (2, 7, 12, 17), layer only: 10 per song 0.23 0.29 0.14 0.12; 40 per song 0.40 0.54 0.68 0.21; all
0.56 0.59 0.90 0.38. FBCSP + SVM from scratch: 10 per song 0.46 0.42 0.62 0.46; 40 per song 0.57 0.56 0.83 0.80.
References with these listeners in training: the 20-listener network 0.748, per-listener FBCSP + SVM 0.690,
per-listener LR on band power 0.625 (15-band features of the earlier run).

- Zero-shot is at chance (0.072), far below the same network trained without any subject layer (0.459): the shared
  filters and head depend on each training listener's own layer.
- Calibration is stable (nothing diverges numerically) and improves with more windows, but at 5-20 windows per
  song it is worse than band-power LR on the same windows, and at 10 and 40 per song FBCSP + SVM trained from
  scratch is clearly better (0.49 and 0.69 against 0.20 and 0.46): pretraining on other listeners gave no
  data-efficiency gain here. With all training windows the calibrated layer (0.608) is slightly above band-power LR
  (0.574) on average, driven by listener 12 (0.90 against 0.60); it is below it for listeners 7 and 17.
- Even with all of a held-out listener's training windows the calibrated network (0.61-0.63) is well below the
  network trained jointly with that listener (0.748).
- Limits: four listeners, one base model, one seed; the calibration recipe was fixed, not tuned, so a different one
  (more parameters, other learning rate or steps) might do better; the early-stopping windows are tiny at small n;
  the FBCSP + SVM baseline was run only at 10 and 40 per song, one draw; the band-power LR here uses 9-band log
  power of the band-passed windows (1,152 features).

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
