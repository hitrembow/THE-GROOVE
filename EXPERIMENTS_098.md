# Research 0.9.8 — kick absence on House and Tech House top loops

User confirmed both real banks contain **no kick** and granted permission for training and distribution of numerical weights without original WAVs. This is the new specification item 10, not a release. No changes to the previously installed 0.9.2 or to 0.9.6/0.9.7 hand-drum weights.

## Product specification 10 — accepted for review

- Auto means acoustic evidence, not an assumption that every loop has a kick. Filename "no kick" can be an optional hint, never a substitute for analysis. Top loops and full drums must both work.
- A low-frequency transient can be a conga, bongo, tom or another instrument; the presence classifier must discriminate rather than fill the fourth-note grid.
- A confirmed absent/unavailable kick cannot appear in the edit matrix or be removed. Remove Kick, including Deep Remove and both Protect Others values, must be an exact no-op when no valid kick source is available. If ambiguous, show a clear unavailable status; preserve audio rather than cut an unverified source.
- Real kick in a full drum loop must remain identifiable and extractable; support single, sparse and off-grid as well as recurrent kicks. Presence and extractability are different states.
- All unrelated supported stems and marker positions must remain unchanged by kick-only policy. No phase/mono degradation or artifacts claimed absent without audio validation.
- Optional expert no-kick input override may be useful, but default Auto still needs a proven kick-presence policy. Suggested release gate: zero false removals on confirmed no-kick independent bank, strong positive sensitivity (target >=95%), compare per-event precision/recall/F1 and extraction SNR; no regression on other categories. Do not equate no false removals with all-instrument classification accuracy.

## Analysis / training

95 stereo 44.1 kHz WAVs, nominal 128 BPM, 50 Tech House and 45 House, no exact gain-normalized PCM duplicates. 94 complete 7.5-second four-bar loops. One Tech House WAV decodes as 7.368 s (header/EOF mismatch), quarantined from complete-loop train/cal/test, not altered. Median spectral energy below 160 Hz: Tech House 0.09%, House 0.06%; maxima 3.33% and 14.5% despite confirmed no kick. Complete Tech House: 39 training, 10 validation/calibration (same source pack); entire House pack withheld. Original 808 recordings 45 train, 10 validation; 16 909 recordings exclusively test for this model (older detectors may have seen them). Historical nonkick real handdrum/tom shot pools preserve earlier source-group partitions. 195 train cases, 80,731 sampled windows, 3,972 positive frames. Audio only from genuine user recordings; known linear mixtures made by adding real kick recordings to kickless top loops, including actual filtering, saturation, pitch variation and amplitude variation. No invented synthetic instruments.

Dedicated 528-feature stereo multiresolution frame network, 96/48 hidden units. Threshold 0.95 (two peaks separated by at least 12 frames), or one peak >=0.995. Epoch 17 selected on 40 validation cases, 20/20 negatives rejected, 20/20 positives accepted; event F1 98.18% on calibration only. These parameters were frozen before compiling/evaluating the reserved bank. Export is int8 numerical weights. Independent gate tests on 150 cases from House (45 original top, 15 paired hard negatives with actual added tom/hand-drum sounds, 45 regular and 45 sparse/processed 909 mixtures): 59/60 negative cases rejected (44/45 actual original House top loops), 52/90 positives admitted (35/45 regular; 17/45 sparse). Event F1 72.05% on all 150; precision 97.37% but recall 57.18%. Gate misses too many previously unseen kick timbres/processed kicks.

## Compiled portable end-to-end results

Probe mirrors normal classification, coherent grid-drum path, neural masks and grid fallback. Filename-independent legacy allow=true, versus proposed learned gate controlling allowKick for all routes. Existing source masks are unchanged; gate denies creation of kick stem when absent/uncertain. Gate markers are not injected into editing timeline. Tests are 45 reserved unaltered House top loops + 15 real-audio hard negatives + deterministic 12 regular/12 sparse 909 mixtures. No human-annotated full commercial drum loop with aligned stems yet.

| Test | 0.9.2 engine paths | 0.9.8 research gate |
|---|---:|---:|
| Actual 45 House top loops with false kick markers via any route | 4 | 0 |
| Actual 45 top loops with false kick isolated stem | 3 | 0 |
| 15 hard negative mixes with false kick markers via any route | 11 | 0 |
| All 60 no-kick cases with false kick isolated markers | 95 markers in 13 cases | 0 |
| Exact no-op upon Remove Kick on 60 negatives | 47 | 60 |
| Positive regular mixes with supported kick stem | 12/12 | 10/12 |
| Positive sparse/processed mixtures with supported kick stem | 12/12 | 3/12 |
| All positives with supported stem | 24/24 | 13/24 |
| Other stems and their hit times unchanged across 84 cases | — | 84/84 |
| Bypass exact/no nonfinite or length error | 84/84 | 84/84 |

Negative exact no-op holds for precision and deep removal, with Protect Others true and false, in all 60 candidate cases. Native top negative maximum deep edit error on baseline 0.169659 normalized amplitude; candidate 0. Negative stereo correlation change in research gate 0. In positives, median removal/solo SNR 6.588 dB baseline versus 1.530 dB gate; decreased due to denied real kicks. Other stems comparison hashes all nonkick mask PCM and event times; it is not evidence that the underlying original classifier or separator is now correct. Gate sample-rate check on six same cases: 44.1 and 96 kHz agree, one positive changes at 48 kHz. Invalid/silent/nonfinite input test passed. Mac/JUCE/FL Studio not built or tested.

Post-hoc conservative rescue diagnostic: retaining baseline whenever it supports a kick stem or >=2 coherent grid kicks preserves all 24 positive supports, but also restores the same 13 false supported negative cases and 13 destructive removals; not an acceptable replacement and not a new held-out test. The next candidate requires complementary negative and positive evidence, actual modern house/tech kick sources across vendor/source groups and real full-drum paired stems. Neither simply disabling kick nor blindly accepting existing stems resolves both halves of spec 10.

**Research only.** Default plugin analysis is untouched; no GUI switch or installer added. Save code/checkpoint and aggregate results, no original audio, per-file feature arrays or private inventories in Git.
