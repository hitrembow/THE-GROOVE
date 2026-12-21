# The Groove — 0.9.5 hand-drum specialist (research only)

The new authorized intake consists of 1,986 valid WAVs, paired Tube versions
included. No original audio is committed. 1,370 WAVs have specific bongo,
conga or tom labels, 616 broadly named percussion WAVs are quarantined from
supervised target labels. The actual recording sessions/articulations are
not documented by the generic numbered filenames. All sounds in training
were from user-supplied audio, including signal processing (filters,
reverb/delay, drive, pitch, dynamics, stereo width, early truncation) and
overlapping/repeated authentic hits. No synthesized percussion.

* Bongo partitions use entire numbered folders (467 train, 105 validation,
  76 calibration, 188 test). Conga partitions are consecutive numbered blocks
  and dry/Tube pairs stay together (107/20/20/40 originals plus their Tube
  versions); tom partitions 90/20/20/30. Near-identical inter-family recordings
  are assigned together. All 1,370 yielded useful windows. This is a within-
  bank holdout, NOT independent recording sessions/manufacturers.
* The new training has 15,000 processed/mixed windows plus 20,000 historical
  and 12,000 prior-intake windows for replay (47,000 total), with held-out
  1,400 validation, 1,400 calibration and 2,600 new controlled test windows.
  Historical data have source-folder/filename weak labels. New dry original
  diagnostic contains 188 bongos, 40 congas, 30 toms plus other heldout drums.
* Compared linear models and two-layer nonlinear heads, frozen embedding vs
  embedding + raw multi-resolution spectral features. Chose exclusively on
  validation, calibrated on separate calibration. Model 1220→160→64→4, active
  independent multi-label outputs conga/bongo/tom/hand-drum family. Other
  scores match 0.9.4 experimental exactly (verified compiled). Numeric
  full-precision checkpoint and portable quantized C++ header only.
* 0.9.5 experimental C++ scored F1 of 85.59% conga, 88.53% bongo,
  93.45% tom and 94.68% hand-drum family on new controlled test;
  83.33%, 97.66%, 89.55%, 95.80% on the labeled dry original diagnostic.
  Historical conga regresses (75.89%→65.55% on historical diagnostic,
  65.96%→59.39% on 0.9.4 controlled diagnostic). Do not promote.
* Separate stress test of 32 programmatically arranged two-bar top loops,
  using only held-out actual WAV excerpts, not generated drum sounds:
  onset+per-window classification with 20ms match tolerance includes missed
  and false hits. Conga improves 37.42→48.06%, bongo declines 60.25→56.77%
  relative to research 0.9.4. This is not a test of original commercial
  mixed loops or separation, but reveals a real short-window/context bottleneck.
* Exploratory margin blending calibrated on validation/calibration after
  first diagnostic. Repeated diagnostics are NOT new blind validation.
  It only partially repairs historic conga regression; not compiled/live.
* Portable C++ parity mean absolute score error ~0.001 across target classes;
  structural tests pass. No changes to the installed 0.9.2 path, no new
  installer, no claimed separation, source audio or stereo quality improvement.
  Next: context-aware onset/ghost hit refinement, authentic isolated audio
  from different recordings and aligned real stems/annotated loops, then
  independent validation and targeted separation. Never ship this head
  automatically over the installed model.

Reproduce from private authorized data: `recognition095.py <workspace>`,
then `recognition095.py <workspace> --raw`, `select095.py research095`,
`export095.py research095 TheGroove/src`, compile the portable CLI with
`--095`, `evaluate095.py <workspace>`, `loop_stress095.py <workspace>`,
`guard095.py <workspace>`. Reports include aggregate metrics only.
