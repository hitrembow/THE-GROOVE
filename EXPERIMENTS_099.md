# The Groove 0.9.9 development beta — grouped separation and editing

The authorized user sample banks remain private and no original or rendered WAV
is included. This is a separate development branch, not replacement of stable
0.9.2. Results are controlled mixtures using real recorded sources and historical
source-group holdouts; no independent professionally annotated full commercial
drum loops with aligned stems have been supplied. All estimates remain beta.

## Training and recognition
- 45,000 training windows: 36,000 with known source components; 9,000 partial
  binary kick/non-kick supervision from genuine kick-free top loops and real
  added kicks. 1,611 unique pool entries used (real recordings, normalized
  duplicate groups handled upstream), 40 Tech House loops for local excerpts
  including the one truncated recording (not treated as a full loop), 10
  calibration and 45 held-out House recordings. The remaining known native
  hand-drum, shaker and hat performances are from source groups held out of fit.
  45 808 training recordings; ten 808 calibration; sixteen 909 diagnostic
  sources. Authentic source signals only; DSP effects, pitch, filtering,
  saturation and decaying delayed reflections, no synthesized drum signals.
- 325→112→80→448 network predicts 64 bands x 7 groups. Kick presence calibrated
  independently on 40 known paired calibration loops. Epoch 8 selected on
  validation, int8 model compiled into the native engine. The context spans
  preceding and following frames. The mixed top audio is never assigned
  false instrument labels for the partial loss. 
- On 7,500 reserved diagnostic windows the raw grouped-mask cross-entropy
  decreases 0.87845→0.73883. This is not onset F1. Other has no positive held-out
  targets, so there is no reliable Other error estimate. 
- Initial hybrid worsened kick/hat results; revised hybrid protects exactly
  old hat and kick masks, including legacy spectral sharpening, and only
  allocates remaining mask budget to other groups. This change was made after
  seeing the initial results and is a post-hoc safety diagnostic, not a fresh
  held-out test. 48 known, overlapping, recorded-shot two-bar mixtures:
  Kick F1 .395→.395, SNR 2.44→2.44 dB; Hats .336→.336, .62→.62;
  Shaker/Tambourine .163→.305, 0→.36 (negative-loop marker cases 2→6);
  Clap/Snare .236→.322, 1.42→2.67; Conga/Bongo .312→.449, 3.15→6.80;
  Toms .221→.375, 2.48→5.65. Stereo-correlation errors reported separately;
  no general phase-free assertion. These are stricter mixed-event benchmarks
  than isolated-source classification. 48/48 exact bypass and finite output.
- Existing 096/097 dense experimental detectors retained independently, OFF
  by default; their training is not implicitly activated in this beta because
  they had increased false markers.

## Kick absence
Separate mask-level evidence, which is not the same as the actual editable
kick stem. Thresholds .75 recurrent or .80 single peak, calibrated on 40
paired cases, 19/20 positive, 19/20 negative correctly handled. Reused
150-case historical diagnostic gate: 84/90 positives admitted, 51/60 negatives
denied. Full compiled legacy-kick-route diagnostic on 84 cases: 0.9.2 baseline
15/60 negative loops had any kick marker, 47/60 exact deep no-op; 099 gate 8/60
negative cases had any marker, 52/60 exact deep no-op. Actual unaltered House
top bank: 44/45 exact no-op, versus 42/45. 23/24 real-kick positives supported
versus 24/24 baseline and 13/24 previous 098 gate. Median extraction SNR
6.588 dB preserved in this diagnostic. The new gate is included in this
explicit DEV beta, not declared perfect. The diagnostic uses the prior
editing routes to measure gate changes in isolation; the full hybrid's
other-family residual processing is separately tested.
Auto uses acoustic evidence, no filename exclusions. In Detection, explicit
Top loop (no kick) guarantees all kick routes disabled; Full drums allows
legacy detection, not a forced kick marker. At unsupported sample rates
Auto conservatively excludes kick; use supported 44.1/48 kHz first.
The full drum paired-stems dataset is still necessary for reliable separation.

## UI / DSP integration (specification 0–10)
- Separate acoustic and editing categories: Hats (three hat types combined),
  Shaker / Tambourine (shared shaker lane; no separate tambourine classifier),
  Clap / Snare and Clap / Snare ghost, Conga / Bongo, Toms conditional on
  low spectrum/body confidence, Kick conditional, Others non-editable.
  Timbale, Crash, rare classes retained in residual; never destructively cut
  just to hide a row. Apply To shows only supported editable categories.
- Clap/Snare deduplication (12ms), decline-tail attack test (75ms),
  main-vs-ghost (22ms grid distance + relative-energy test), complementary
  stereo-linked ownership fades on one combined estimate. Can still leak when
  same-family hits overlap or reverb creates a strong new attack. Grid
  structural main and open hats retain prior lock after grouping. Existing
  explicit unlock retained. Main and ghost are independently editable.
- Deep removal attenuates only unassigned residual plus selected isolated
  audio; never multiply the complete mix, even in aggressive mode. Protect
  Others additionally limits residual attenuation around competing hits and by
  target likeness. Deep remains approximate and may affect mixed residual.
- RE-GROOVE drops unused reference row; Generate alone accepts dragged
  reference, analyzes it asynchronously using grouped separation, transfers
  selected shaker or hand-drum rhythm with amplitude estimates to **loaded
  one-shot only**. Reference 8 bars maximum. New 32-slot aggregate pattern
  clusters (8 each family) from 104 labeled shaker/tambourine and 466 hand-drum
  training loops, 68,282 estimated onsets, dynamics/accent/microtiming from
  recordings. Reserved partitions analyzed separately. Pattern quality still
  needs producer listening. No raw rhythm or audio distributed.
- Existing independent move, snap/free, preview/export and hit drag remain.
  Single-hit export adds short entry and exit fades. Solo extraction ignores
  output mutes/remove flags, maintains source estimate. No claim of
  phase-perfect unmixing.
- Portable compiled functional checks on 15 real top loops in explicit
  no-kick mode: 15/15 exact bypass, finite, structural lock and other marker
  preservation; 63 precision remove-vs-solo identities exact; 22 manual moves;
  23 nonempty reference transfers; 15 generated audible-buffer structures
  finite, using actual supplied shot. Four structural suites passed including
  297 pattern structures. These are DSP tests, not actual DAW drag or UI tests.
  A generation gain floor regression found by existing tests was corrected
  from .06 to .09 and structural suite rerun.
- Native macOS VST3/AU build and installer validation defined in private branch
  CI. No Developer ID credentials; beta installer is not notarized. FL Studio
  interaction, musical listening and security approval require real Mac testing.

Detailed aggregate metrics: training/metrics_099.json.

Additional gate rate diagnostic: 10/12 matching decisions across 44.1/48 kHz
on the same four no-kick, four regular and four sparse positive recordings.
Both changed outcomes were real-kick positives; all four no-kick outcomes
were stable. Cross-rate calibration still needs work. First Mac compiler run
caught an obsolete hidden multi-one-shot selector callback; removed it (single
loaded one-shot is intentional) and restarted native validation.
