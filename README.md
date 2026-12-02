## The dataset

Four people with Parkinson's disease and freezing of gait (FOG), coded CF01, CF02, CF04, CF05, each with two ECoG
strips (2 x 16 contacts, 3 mm pitch), two STN DBS leads (8 contacts each) and leg EMG, recorded on one Ripple system at
7.5 kHz over 4-7 hospital days (treadmill, overground and seated tasks, some with cortical stimulation). D-Flow treadmill and motion capture are linked to the Ripple clock by
frame pulses or a gate. You can also access stimulation logs, BCI sessions, recording sheets, impedance tests, and lab analysis products. CF05 is held out in my experiments.

## Data Access Interfaces

`rel` is a path in the dataset (`CF04/20260525/neural_recordings/CF04_0058.nf6`); `stem` names a recording (`CF04_0058`).

| Function | Reads |
|---|---|
| `fog.io.path(rel)` | local path of any file (`FOG_ROOT`, else a Hugging Face download) |
| `fog.io.listing()` | all dataset paths |
| `fog.io.files(stem)` | a recording's files by kind: Ripple files, lab FIFs, stimulation logs |
| `fog.io.nsx(rel)` | Ripple `.nf6 .nf3 .ns2 .ns5`: header, channel table, memory-mapped samples |
| `fog.io.read(rel, ids, a, b)` | samples in uV (`.nf*`) or mV (`.ns*`); fill values -> NaN; `raw` entries of 256-entry files |
| `fog.io.local_start(h, stem)` | local start time of a recording (headers are UTC, day field off by one) |
| `fog.io.nev(rel)` | `.nev` stimulation packets and digital events |
| `fog.io.stim_trains(ev)` | stimulation pulses grouped into trains |
| `fog.io.stim_log(rel)` | stimulation parameter logs (one row per train, no time stamps) |
| `fog.io.xfg(rel)` | Trellis configuration (XML) |
| `fog.io.fif(stem, hmm=False)` | lab FIF (MNE_Preprocessed or HMM_Prepared) and its FOG episodes on the raw Ripple clock |
| `fog.dflow.table(rel)` | D-Flow marker and treadmill `.txt` files |
| `fog.dflow.mox(rel)`, `tpose(rel)` | gait-analysis `.mox` channels; calibration pose `.tpose` |
| `fog.dflow.sync(stem)` | frame-pulse runs and gate segments on a recording's `.ns2` |
| `fog.dflow.walks(stem)` | a recording's D-Flow walks with the Ripple time of each marker row |
| `fog.dflow.heel_strikes(force)` | heel strikes from a force plate |
| `fog.other.sheet(rel)` | recording sheets, electrode map (`.xlsx`) |
| `fog.other.impedance(rel)` | impedance tests by Ripple channel id |
| `fog.other.brainvision(vhdr)`, `openvibe(rel)` | BCI sessions: BrainVision (via MNE) and OpenViBE `.ov` (signal, stimulation codes) |
| `fog.other.xgb_predictions(patient, kind)` | the lab's XGBoost leave-one-recording-out predictions |
| `fog.other.load(rel)` | any other kind: HMM results, PSD tables, model metadata, closed-loop logs, scripts; pickles and scans as paths |
| `fog.features.annotated()`, `recording(stem)` | annotated recordings of CF01, CF02, CF04; their features on 100 ms bins |

Pitfalls: FIF values are uV though labelled V; lost samples are fill values; HMM_Prepared
annotations start at the crop; four damaged `.nf6` headers; CF02's EMG is one shared signal; the lab's HMM states run at
7.5 kHz, not 250 Hz.

## Experiment 1: cross-validation does not protect against slow drift

After [Harris's preprint](https://www.biorxiv.org/content/10.1101/2020.11.29.402719v3.full). **Question:** does a cross-validated decoder look successful on targets unrelated
to the brain, only because both drift?

**Method.** (a) In 24 annotated recordings (CF01 9, CF02 6, CF04 9), 10 band-power features (5 bands x ECoG/STN mean,
1 s) decode targets drawn independently of the data (Harris's continuous and block generators, random walk, white noise)
by least squares; success = held-out MSE below the training mean's; 1000 replicates; plus Harris's ensemble session
permutation. (b) Logistic regression from time, DC level and 0.1-1 Hz power to the real FOG labels (23 recordings).

**Run.** `python experiments/exp1_cv_drift.py` (about 1 min on 12 cores with cached features; a first run downloads the FIF,
`.nf6` and `.nev` of the 76 annotated recordings, about 66 GB, and caches their features: 17 min here).

![Experiment 1](figures/exp1_cv_drift.png)

**Key numbers** (`results/exp1_cv_drift.json`), share of replicates called a success:

| target | random 10-fold | 10 blocks | leave one recording out | session permutation |
|---|---|---|---|---|
| continuous | 0.913 | 0.570 | 0.244 | 0.018 |
| block | 0.911 | 0.533 | 0.526 | 0.017 |
| random walk | 0.913 | 0.515 | 0.261 | 0.031 |
| white noise | 0.036 | 0.037 | 0.274 | 0.036 |

(b) Slow features "decode" FOG in 0.91 / 0.74 / 0.78 of recordings, median AUROC 0.83 / 0.72 / 0.75 (random folds /
blocks / leave-one-recording-out), but the session permutation gives p = 0.15.

**What it means.** Random 10-fold CV calls a decoder of meaningless targets successful 91% of the time and contiguous
blocks about half the time, because band power and any drifting target correlate by chance within a recording; white
noise, which does not drift, almost never succeeds. Only the session permutation stays near 5%. With real labels, time
and drift alone "decode" FOG under every split yet carry nothing recording-specific: freezes follow the protocol's
timing, so FOG decoders here need this baseline and a session-level null.

**Limits.** Three patients, one feature set; leave-one-recording-out is not a 5% test (white noise 0.27); the session
permutation has little power for weak slow relations.

## Experiment 2: elapsed time alone ranks FOG windows within a recording

**Question:** how much of FOG "decoding" can a clock do, with no brain signal and nothing fitted?

**Method.** The windows of the lab's saved leave-one-recording-out predictions (100 ms steps; the lab's FOG label
includes its pre-FOG windows). In each recording with both labels, the time since the start of the lab's analysed
segment is the score: AUC per recording, median per patient, sign test against 0.5. Also the share of windows labelled
FOG in each tenth of a recording.

**Run.** `python experiments/exp2_time_alone.py` (a few seconds; reads three small CSV files).

![Experiment 2](figures/exp2_time_alone.png)

**Key numbers** (`results/exp2_time_alone.json`):

| patient | recordings | median AUC of time | recordings above 0.5 | sign test p | FOG share of first / last tenth |
|---|---|---|---|---|---|
| CF01 | 14 | 0.67 | 13 | 0.002 | 0.21 / 0.47 |
| CF02 | 13 | 0.67 | 11 | 0.02 | 0.03 / 0.44 |
| CF04 | 23 | 0.78 | 22 | < 0.0001 | 0.00 / 0.29 |

**What it means.** Freezes are rare at the start of a recording and common later, so the clock alone ranks FOG windows
above non-FOG windows in almost every recording (median AUC 0.67-0.78). A FOG decoder on these data has to beat this
clock, not 0.5; Experiment 3 therefore puts time in its baseline.

**Limits.** One rater's labels, precise to about 1 s; only the recordings and segments the lab scored.

## Experiment 3: what neural activity adds about an imminent freeze beyond time and body

**Question:** once time and the body are known, does ECoG/STN activity say more about a freeze about to start?

**Method.** 100 ms bins of the 53 clock-linked treadmill walks in annotated recordings; positive = FOG onset 0.5-1 s ahead, negative = no FOG
within 3 s. Baseline: time, leg EMG and marker kinematics over the last 0.5 s and 2 s, time since the last heel strikes;
plus six-band ECoG/STN power over the same spans. Logistic regression, leave one recording out within patient; AUROC
gain against 100 circular shifts (>= 10 s) of the neural features. Secondary target: a heel strike in the next 0.2 s.

**Run.** `python experiments/exp3_neural_surplus.py` (about 2 min on 6 cores with cached features; reads the `.ns2` and D-Flow files).

![Experiment 3](figures/exp3_neural_surplus.png)

**Key numbers** (`results/exp3_neural_surplus.json`):

| patient | positive bins | baseline AUROC | neural gain | p | gain of a planted 0.5 SD signal |
|---|---|---|---|---|---|
| CF01 | 474 | 0.640 | -0.008 | 0.39 | 0.080 |
| CF02, no usable EMG | 239 | 0.796 | +0.066 | 0.020 | 0.143 |
| CF04 | 342 | 0.804 | -0.009 | 0.34 | 0.068 |

Next heel strike, CF01 / CF04: baseline 0.892 / 0.930, neural gain -0.022 / -0.001; CF02's force plates read zero.

**What it means.** Given time, EMG and kinematics, band power adds nothing measurable about a freeze 0.5-1 s ahead in
CF01 and CF04, although a planted 0.5 SD neural signal would add 0.07-0.08. Only CF02, whose baseline is poorest (no
usable EMG, plates disconnected), shows a gain. A "neural surplus" depends on how rich the movement baseline is; here nothing shows that cortex or STN warns of a freeze
beyond what the body already shows.

**Limits.** FOG labels are precise to about 1 s, bins of one onset are not independent, treadmill walks of three patients only.
