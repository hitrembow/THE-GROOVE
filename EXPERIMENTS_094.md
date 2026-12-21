# 0.9.4 recognition research: new labelled sample banks

Research branch based on 0.9.3 research commit 7c9161945c4f839a749fb9c786b791d04b5b0a62. User explicitly authorized training and distribution of numeric model weights; no WAV or per-recording intermediate data committed. Default plugin recognition, audio separation and editing remain unchanged.

## Dataset and method

- New input 354 WAV, 353 valid distinct normalized PCM hashes, one exact duplicate against prior supervised inventory or new intake. 21 near-identical early-waveform groups screened at 11.025 kHz (gain/polarity and small alignment tolerance). Near-duplicate groups share a partition; not full cross-corpus perceptual deduplication.
- 147 new training source recordings, 30 validation, 25 calibration, 151 test/diagnostic reserve. Entire Hats Vol.1 and EDM Impact Claps / Short Impact Snares folder families reserved, plus selected layered and shaker one-shot groups. Remaining related intra-bank groups held out by source. 116 original one-shots, 25 weak-tagged loops, 10 ambiguous shaker-hat samples unscored. Folder/filename labels are weak, not professionally event-annotated.
- Native clap-layer-snares receive positive clap AND snare targets. Generic hats mask open/closed negatives; new labelled loops use weak family positives instead of treating every unknown class as absent; rides used as hat/shaker confusers, not fabricated crash labels. Same C++ onset function as 0.9.3, sensitivity 65 micro mode, not exact default GUI config.
- 20,000 retained historical training windows plus 12,000 new augmented real-source windows. No generated percussion, only effects and overlaps on actual recordings. New examples frequently combine newer upper-drum sounds with true historical conga and bongo contexts. Historical partitions fixed. New models evaluated on 1,200 validation and 1,200 calibration examples; independent new test 2,000 controlled windows uses reserved new recordings and historical diagnostic hand-drum contexts. Historical 2,000-window diagnostic reused; prior models may have seen historical sources.
- Two frozen-embedding adapters compared using validation: regularized linear and prior-centered linear. Selected linear (75.83% validation mean across old/new, versus 74.90%). Thresholds on validation/calibration only. Quantized numeric adapter compiled in C++ with mean absolute probability error 0.00347 on new controlled test. Experimental API only.
- Original input test uses cut/normalized onset windows, no artificial augmentation. Only three reserved shaker one-shots and eight open hats, so those original one-shot scores are highly uncertain; the weak loop coverage is NOT event-level recall.

## Same controlled new test, compiled F1 (%)

| Class | 0.9.2 | 0.9.3 transfer | 0.9.4 transfer |
|---|---:|---:|---:|
| Open hat | 46.2 | 45.6 | 54.1 |
| Closed hat | 45.9 | 54.2 | 67.0 |
| Hat family | 59.4 | 67.9 | 80.1 |
| Shaker | 40.2 | 44.5 | 59.3 |
| Clap | 62.4 | 88.0 | 90.6 |
| Snare | 32.6 | 69.4 | 87.2 |
| Conga | 54.4 | 59.3 | 66.0 |
| Bongo | 74.5 | 67.5 | 79.8 |
| Macro F1 (8 overlapping labels) | 51.94 | 62.04 | 72.99 |

Original one-shots: clap 92.3% F1 (42 positive), snare 92.5% F1 (62 positive), both tags correctly present on 12/12 native clap-layer snares (0.9.2 1/12, 0.9.3 transfer 8/12). New original macro 67.36% versus 61.35% baseline; shaker only 3 positives, 16.7% F1 caused by false positives on hats/claps/snares. Open-hat original F1 46.2% vs baseline 80.0%, only 8 positives. Do not claim release-quality recognition.

Historical diagnostic: 0.9.2 75.62%, 0.9.3 transfer 79.55%, 0.9.4 transfer 79.44%. Guarded offline decision 0.9.3 79.85%, 0.9.4 80.05%; only closed hat and conga passed conservative historical and new validation/calibration gate. New transfer snare F1 69.7% historical vs baseline 80.8%; do not promote globally. New controlled macro and historical diagnostic macro have different corpus difficulty and must not be directly compared. No changes to installed recognizer.

## Hand-drum data gaps

Historical inventory: 297 bongo recordings, none shorter than 1.35 s; 184 conga recordings with 11 short 808 conga shots; 8 timbale recordings, none short. Mostly weak loops, not isolated physical articulations. Need isolated high/low bongo (macho/hembra), acoustic quinto/conga/tumbadora, open/mute/slap/bass/touch/ghost/rim articulations, across recording sessions and microphones; real aligned per-instrument stems plus mixes for blind presence, onset, separation and phase validation. Timbales secondary. Historical directional confusion shows new model still false-positive conga for 20.6% of bongo-only-class mixed windows; classify and separate are distinct.

## Reproducibility

Use local authenticated corpus and the private 0.9.3 generated datasets/split. Run training/recognition094.py with workspace root containing research093, recovered, upload, and TheGroove. Then training/export094.py research094 TheGroove/src. Build CLI via CMake target groove_cli or g++17 directly; place portable candidate exe at research094/groove_cli094. Run training/evaluate094.py workspace_root. Numeric checkpoint archives contain only learned weights, thresholds, mean, scale, and active class IDs. Structural tests 0.9.0, 0.9.1, 0.9.2 plus experimental silence guard passed. No installer compiled, no true natural-loop F1 or individual instrument extraction metric verified.
