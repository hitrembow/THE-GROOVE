# TG-0914 native equivalence

Local C++17 decision-stage CLI evaluated frozen telemetry for 109 clips / 9746 windows. All 109 original WAV SHA-256 hashes matched telemetry. 003-A: TP 41, FP 3, F1 0.8817204301075269, 109/109 decisions. 004-exp: TP 48, FP 21, F1 0.8135593220338984, 109/109 decisions, maximum absolute score error 2.220446049250313e-16.

This is decision-stage parity only, not end-to-end WAV feature extraction parity. Native resampling, AC, YIN, FFT, onset extraction and region output parity remain required. Do not integrate UI or dispatch the beta build before that gate passes. Phase 1 and Phase 2 rejected; Phase 2 holdout consumed. No production DSP changes.
