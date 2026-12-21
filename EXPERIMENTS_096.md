# The Groove — 0.9.6 family-only recognition (research)
User-approved family: Conga/Bongo, no visible subtype classification. The
836 WAVs in Bongos.zip were byte-identical to the prior approved bank;
they are not duplicated in the training corpus. All usable 467 training
bongos and 214 conga recordings/Tube variants are cycled through the model;
105/76/188 bongos stay in validation/calibration/test, respectively. All
329 named historical training hand-drum loops are used in native refinement.
Old splits retained; 909 kick group withheld from the new dense model.
No audio or per-recording features/manifests committed.

## Dense detector
The new family-only binary onset network (528–128–64–1) sees stereo power
spectra of 512/2048 samples, 220-sample hop (4.99ms), 8 context positions
covering pre-onset and post-onset. Outputs family onset evidence continuously
rather than requiring a general transient and truncating its tail at the
next transient. No tempo/grid snapping. Labels are exact authored placement
positions of authentic processed WAVs, or lower-weight proxy onsets on
named authentic isolated loops (not human-annotated truth). Initial 153,276
frames + 185,329 native refinement frames, both positive and negative;
338,605 total frames, not 338,605 individual source recordings. Includes
real tails, repeats, overlapping strokes, soft ghost notes, saturation,
filter, reverb, delay, pitch and stereo variations. All known sources
partitioned as in previous experiments; no sorted test scores used for
selection; independent cross-vendor validation still required.

Select two head widths/epochs by validation, refine with full native training
loops and select at epoch 9, calibrate independently (threshold 0.75; 3-frame
NMS). C++ int8 weights and matching frontend; compiled Python score parity
mean absolute error 0.0017–0.0035. No modification of existing recogniseAt.
Separate branch of installed 0.9.2; no Mac/JUCE full UI build run.

## Results (compiled family-only 20ms one-to-one matching)
* 80 new controlled arranged loops: 0.9.2 56.6% F1, 0.9.5 63.4%, 0.9.6
  78.9% (1105 TP, 322 FP, 269 FN, median matched error 1.97ms). From 0.9.5:
  369 extra detections, but 110 extra false positives. Precision 77.4%,
  recall 80.4%.
* Repeated 32 arrangements from 095: 70.4% → 89.6% F1, using the same
  family-only matching protocol for both heads, not the earlier all-event
  matching score 62.5%. Repeat diagnostic, not new blind source recordings.
* All 47 held-out named native loops with nonfamily accompaniment: 50.1% →
  63.1% F1 against weak automatic source onset reference, not an annotated
  commercial loop metric. False positives increased.
* Dry original 387 onset diagnostic: 228 family references (all 228 located
  at first attack), 159 other sounds. 64.1% → 78.6% event F1, counts false
  tail hits as errors. Not same metric as 095 window-presence classification.
* Same 12 heldout loop resampled at 44.1/48/96 kHz: 80.31/80.30/80.31% F1.
  Matches at common sample coordinates. No claim independent datasets.

## Grouped editing and UI
Optional research adapter combines only already supported conga/bongo masks
to private canonical slot 6 (visible lane/Apply To name Conga/Bongo). The
dense detector supplements the family timeline only when the isolated stem
has local energy; legacy markers retained where no confident dense event.
The existing other masks and marker positions are unchanged. Stage grouped
lane/colour, mute/solo, mixer, Deep Remove, selection, pattern-transfer
and drag naming for next UI. Pattern Transfer combines family stems and hits.
Compile option GROOVE_EXPERIMENTAL_HANDDRUM096 defaults OFF, never enable on
main without acceptance. Mac GUI not built/tested in this execution.

16 actual heldout-source mixtures with exact clean components: all supported;
nonfamily DSP stems and markers exact unchanged 16/16; bypass exact 16/16;
group solo equals old two-mask solo, stereo correlation identical at bypass;
group removal is exactly original minus extracted family. Manual move
successful 16/16, other marker positions unaffected, finite audio and exact
length; family transfer nonempty 16/16. Median extraction SNR ~4.73dB (same
as legacy), other retention ~6.96dB: separation quality remains insufficient
for professional release. These invariants are not proof of artifact-free
time edits, perceptual phase or mono compatibility. Structural tests pass.

## Release gate
Promising onset-localization advances, but mixed-loop false-positive rates and
native timing recall need continued improvement; no 95% claim. Do not
replace the installed engine. Require real annotated loops, aligned isolated
stems, a new source-group holdout, perceptual quality QA, Mac VST3 CI and
user approval. Code and numerical weights only in private research branch.

Reproduce: handdrum096.py WORKSPACE; native096.py WORKSPACE (prepare/refine);
copy model_refined.npz to model_final.npz; export096.py research096
TheGroove/src; compile CLI/group096_probe; evaluate096.py WORKSPACE;
group096_test.py WORKSPACE; sample_rate096.py WORKSPACE (CLI same binary
named groove_cli096_sr). Use fixed PYTHONHASHSEED if regenerating comparisons
in a new environment; source-group role is fixed, random ordering may vary.
