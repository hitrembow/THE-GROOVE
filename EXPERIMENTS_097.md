# 0.9.7 research — real hand-drum performances

The user authorized training and distribution of numerical weights from the new bank. **No audio, derived audio, per-file feature vectors or private inventory are included.** The trained checkpoint and int8 C++ model are research only. 0.9.2 installed version and 0.9.6 candidate remain unchanged as release paths.

## Bank and protocol

229 stereo 44.1 kHz WAVs, 192 loops and 37 shots/fills, 29 min 30 s of audio; no duplicates within the bank after gain-normalized PCM hashing. Congas 81+14; Djembe 56+10; Akete 30+5; Rebolo 25+8. All map to the family CONGA/BONGO. Complete source-instrument partition: Conga and Djembe 161 recordings for training; Rebolo 33 for validation; Akete 35 for final test. Same-session loops and corresponding shots stay together. The latter two folders are analyzed but not optimized into this checkpoint. Historical split remains unchanged; there is no new external human-annotated corpus. Acoustic analysis plus generic detector supplies weak native onset references; 15 best shot-to-loop waveform correlations >=0.85, including 6 >=0.93 corroborating an onset within 20ms. Correlation is not proof of identical source. Long shot files/fills are processed intact. For controlled mixtures, cropped authentic shot/fill attacks with short fade tails are placed at logged locations. Some nearby attack/tail ambiguity remains; these are not commercial mixed loops with human annotations. Training variants use real audio and DSP (filters, saturation, delay, stereo width, gain). No synthetic drum instruments.

New 407,822 sampled candidate windows, 29,350 weak native training references across two versions of each train recording and 1,663 controlled reference placements. Fit sampled 310,000 windows (140k new, 105k historical controlled, 65k historical native). Initialized from 096. Five epochs evaluated; epoch 1 selected by validation objective. Final gated calibration checked alpha, threshold and gap on old validation/calibration plus Rebolo validation (no test used); selected alpha 1 (no blend), threshold 0.6, gap four frames. The alternative initial calibration threshold 0.5 was NOT exported. Shared 096 528-feature frontend with stereo power and 220-sample hop. Candidate model C++ int8 quantized; mean absolute score difference to Python 0.00348.

## Frozen compiled tests (one-to-one F1 within 20 ms)

| Test | 096 F1 | 097 F1 |
|---|---:|---:|
| 80 historical controlled mixtures | 78.90% | 78.42% |
| 47 historical native mixtures (weak proxy) | 63.05% | 65.34% |
| 35 new Akete isolated recordings (weak proxy) | 67.50% | 71.87% |
| Same 35 new recordings mixed with held-out real nonfamily shots (weak proxy) | 60.58% | 63.25% |
| 32 controlled mixtures using four reserved Akete shot/fill attack sources | 50.55% | 59.79% |
| 387 historical isolated shot event diagnostic | 78.62% | 71.14% |

Historical controlled TP 1105→1168, FP 322→437, FN 269→206. Historical bare shots: 228 family attacks detected by both, extra hits increase. Negative-only historical shot FP 92→155; historical 5 negative-only loop FP 16→24; new 4 negative-only loop FP 15→28. The new isolated-recording proxy is the strongest improvement with FP 588→564; mixed-reference recall 49.88→57.66%, precision 77.14→70.04%. New hand-drum timbre breadth improves sensitivity, not universal accuracy. Rebolo validation results were used during selection; cannot call those independent test results.

## Quality and integration

Portable C++ structural suite passed. In 16 controlled mixtures with known authentic components, all 16 family supported, all other stems and marker positions unchanged on grouping; 16 successful manual moves with other marker positions unchanged, lengths preserved and finite samples; 16 nonempty Pattern Transfer results. Bypass and grouped solo equality to prior mask sum exactly zero max abs error. Median family extraction SNR 4.729 dB (unchanged); remaining-other SNR 6.957 dB. This candidate changes onset recognition, not spectral masks; **does not demonstrate improved extraction/removal or phase-free editing.** Three-rate diagnostic (same 12 loops) F1 79.14/78.95/78.76 at 44.1/48/96 kHz. MAC/JUCE/FL Studio not built or tested. Optional research adapter GROOVE_EXPERIMENTAL_HANDDRUM097 is OFF default. 096 remains available independently.

Decision: preserve the learned candidate, do not release or activate; next work needs strong nonfamily hard-negative evidence, more precise labels in complete performances, and a truly independently annotated hand-drum mixed/clean paired benchmark. Do not repeatedly tune parameters on these final test files.
