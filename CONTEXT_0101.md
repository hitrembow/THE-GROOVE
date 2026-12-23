# The Groove 0.9.11 development beta
This is a private development build, separate from 0.9.10 and stable 0.9.2.
Only source, numeric weights and aggregate metrics are committed. No WAVs,
audio-derived training tensors, or private sample filenames are distributed.
## Core
- Immutable source slot and event ID distinguish estimated audio ownership
  from the editable category. Manual rename/reclassify does not fabricate a new
  clean stem. Others is the residual estimate (original minus supported
  stems); leakage and overlapping sounds can remain in it. Solo, persistent
  mute, remove, gain, move, duplicate, event extraction and reassignment use
  the same source region. Neutral settings are exact bypass.
- Context graph uses source/target positions, energy, relative grid timing,
  overlaps and previous tails. Smart Move ranks nearby candidates using
  native timing, family-specific range scaled by tempo/spacing, and previous
  learned rhythm priors. Exact compatible clap/hat/shaker layering is favoured;
  same-family near hits and spectral-family overlap get soft penalties.
  Local waveform correlation can warn of opposite polarity at the chosen
  position; no indiscriminate sign reversal or destructive timing changes.
  These are deterministic context rules, not a trained graph neural network.
- Deep uses a raised-cosine, stereo-linked envelope based on confirmed onset
  and event extent; aggressive mode (Protect Others off) ducks the remaining
  complete mixture, accepting collateral attenuation. Protected mode cuts
  only residual with neighbour guards. Optional quarter-note sidechain release
  follows source BPM and defaults off for legacy sessions. Precision subtracts
  the estimated target, not a guarantee of isolated stems.
- Source/host tempo remain separate. JUCE host BPM read in processBlock; local
  fallback if absent. Offline stereo-linked attack-anchored overlap/add tempo
  adaptation for preview/render at valid host tempo, independent preview
  transport; not full DAW phase/transport sync or guaranteed transparent
  stretch at extreme ratios. Generate uses explicit output tempo and selected
  LENGTH to crop/repeat transferred target events and relative accents.
- Waveform selected regions show estimated stem audio, stable source lookup,
  contextual solo/mute/remove/duplicate/velocity/reclassify/name controls,
  snap/smart/free, both/waveform/lanes views, wheel zoom/pan, and drag guide.
  Actual individual FL Studio UI gesture/drag testing is still needed.
  Name per event, not arbitrary new separated custom-stem lanes.
- Preview swaps crossfade 4ms; atomic boundary fades retained. Phase risk
  warning in Smart Move; automatic polarity alignment of one-shots and full
  loop-seam quality validation remain pending. No claim phase perfect.
## Training, evaluation
Six fine-tuning epochs on 36,000 supervised real-recording mixture windows
and 9,000 partial kick-only windows; selected epoch 2 on 5,500 calibration
windows. 7,500 historical reserved diagnostic windows. Weights trained to
emphasise priority family spectral mass and penalise leakage; kick gate and
legacy hat/kick masks untouched. New grouped mask used for non-protected
families only. Reserved priority macro relative mask error .7463 -> .7274,
cross-entropy .7388 -> .7776 (worse), not detection accuracy.
30 independently arranged one-bar mixtures of real recordings from a
previously reserved source group; not a new independent corpus or natural
loop annotation. At 20ms one-to-one matching F1 old -> candidate:
kick 48.4 -> 48.4; hats 45.5 -> 45.5; shaker 36.6 -> 36.3;
clap/snare 42.6 -> 43.1; conga/bongo 58.2 -> 59.1; tom 55.9 -> 55.2.
Median extraction SNR improved on all four changed families in this diagnostic,
including shaker 1.85 -> 2.17 dB, clap 2.53 -> 2.79, hand drums 6.89 -> 7.11,
toms 4.00 -> 4.66. Small event F1 losses for shaker/tom accepted for this
development beta, not declared general improvement. More aligned native
multipista data and blind listening required; 95% not achieved.
12 user-confirmed kick-free actual top loop excerpts: exact bypass, finite and
correct tempo/transfer length, valid unique IDs, grid locks, kick exclusion
12/12. 65 removal decomposition checks, maximum numeric error zero for
precision subtract estimated stem; 65 Deep changes, 18 nonempty transferred
patterns. These tests are arithmetic/regression only, not proof of clean
removal, correct classification or musical quality. Six structural suites
include new context tests and old five. Real input audio stays private.

## Deep Remove follow-up validation
The first aggressive implementation was rejected after measuring the actual
known-stem tradeoff. It retained only about 11–15% average neighbouring
waveform projection in the 16 clap/17 hand-drum mixed cases. Refined version
uses short, actual per-event body evidence and target-dominance taper with
stereo-linked gain; no whole-tail full-volume gate.
Median target amplitude projection remaining Precision -> refined Deep:
Clap/Snare .421 -> .224; Conga/Bongo .211 -> .085.
Other amplitude projection retained: clap .857 -> .691; hand drums .966 ->
.867. These are least-squares amplitude coefficients against the known target
and other signals, not recognition precision or perceptual ratings. Deep
still changes neighbouring instruments, and cannot guarantee inaudible
residue. Same diagnostic used to tune the refined envelope; not blind.
Generate warns of strongly anticorrelated overlapping one-shot segments when
creating/transferring. It never flips polarity automatically. Editor view,
movement and host-sync choices are persisted in host state, but loaded audio,
edits and custom names are not yet serialized to project state.
