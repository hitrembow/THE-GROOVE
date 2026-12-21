# The Groove 0.9.12 — Adaptive Engine (development beta)

## Changes
The new offline training pipeline recombines recordings from the authorized corpus, not synthesized instruments. It learns bar-level timing and relative accents from 1,802 bars of family-labelled recordings (1,268 hand drums, 364 shakers, 140 hats and 30 claps), extracts 5,674 candidate articulations from real hat/shaker loops, and builds aligned source mixtures with per-family target stems. Extracted articulations are not independent recordings; their labels and endpoints are inferred. Kicks/claps also use musical placement rules, not a fully learned natural multitrack distribution. Grouped Conga/Bongo and Shaker/Tambourine remain intact as editing families.

2,100 training arrangements: 900 initial, 420 targeted difficult recombinations, 420 intact-loop recombinations and 360 context arrangements. Training/validation partitions are carried forward by historical source groups with duplicate PCM grouping. No WAV files or training feature caches are packaged. Only numeric model weights, source code and aggregate metrics. No DAW usage telemetry or automatic training at runtime.

The detector is multi-label (simultaneous events), with relative-gain and context features. It distinguishes candidate overlapping families without requiring a hit on each grid subdivision. The separator blends the trained spectral masks with stereo-linked constraints, preserving an exact residual to reconstruct the unedited mixture. The current model retains the 0.9.11 kick detector/mask and conservative tom mask because the experimental kick component regressed on the fixed test. Atomic region and context editing are retained. The refined recognition is also used for reference analysis in Generate; the recombination pipeline itself is for offline training, not a new exposed creative Generate mode.

## End-to-end results
All event metrics below are micro-aggregated per category on known mixtures of real sources, matched one-to-one within 20 ms. The across-category macro F1 weights each group equally. These are not measurements on arbitrary commercial top loops.

| Category | Prior 0.9.11 F1 | 0.9.12 F1 (fixed retest, 100 mixtures) | Fresh comparison (48 mixtures, prior -> new) |
|---|---:|---:|---:|
| Kick | 35.8% | 35.8% | 36.0 -> 36.0% |
| Hats | 27.5% | 49.7% | 31.1 -> 54.9% |
| Shaker/Tambourine | 41.8% | 59.4% | 40.5 -> 60.2% |
| Clap/Snare | 35.8% | 38.9% | 36.8 -> 52.4% |
| Conga/Bongo | 45.9% | 70.1% | 44.9 -> 70.9% |
| Toms | 43.4% | 43.6% | 45.0 -> 44.7% |
| Macro | 38.4% | 49.6% | 39.0 -> 53.2% |

The fixed set was examined to choose the kick rollback; the extra 48 arrangements were rendered after freezing that choice using the same reserved recording sources, so are a new arrangement test, not a new external library. Conga/Bongo fixed precision 86.1%, recall 59.1%; fresh precision 84.9%, recall 60.8%. Hats false positives and clap precision remain major problems. The goal of 95% across instruments has not been reached.

Known-source separation SNR (mean of family medians): fixed 2.22 -> 2.96 dB; fresh 2.30 -> 2.88 dB; 60 mixes of intact original isolated loops and known overlays 1.62 -> 2.00 dB. The last set has no annotated onsets. Hand-drum SNR on intact loop set slightly declined (5.50 -> 5.37 dB); shaker stereo correlation error increased in this set, despite improvements on shot mixtures. Stereo-linked masks do not guarantee absence of audible phase issues.

In 45 unchanged user-confirmed kick-free top loops, Auto still falsely detects a kick in one loop (same as prior), while 45/45 unchanged renders reconstruct exactly. Explicit no-kick mode remains available and does not create kick hits. No other category has ground truth labels in these actual natural top loops. No claim of natural-loop recognition accuracy is made.

40 known-source removal mixtures: median amplitude projection remaining in Deep Remove went from .302 to .227 for Clap/Snare, .196 to .160 for Conga/Bongo, .696 to .347 for Hats, and .453 to .351 for Shaker/Tambourine. Lower target is better, but non-target projection also fell (clap .844 -> .763, conga .804 -> .694, hats .921 -> .835, shaker .874 -> .843). This is intentional aggressiveness, not perfect separation. Precision is more protective; kick removal did not improve in this test. The tests do not establish perceptual inaudibility of residuals or phase artefacts.

12 real top-loop engine action tests: 12 exact bypass, finite/correct transfer length, protected grid, unique event IDs, Others supported, explicit no kick, 58 checked removal operations with zero arithmetic discrepancy, 57 Deep changes and 10 successful reference transfers. These are DSP smoke tests, not a real FL Studio listening session. The seven structural suites are built with active assertions in CI.

## Next validation
The highest-value addition is a producer-labelled, independent set of untouched top/full drum loops with correctly aligned individual stems and event times; reserve whole recording/pack groups, not random chops. Annotate quiet hand articulations, ghost notes, and exact overlays to score tail fragmentation, target bleed, untouched stereo and audible results. Retain the old beta until native installation and listening checks are complete. No audio from the training archive is distributed.
