# The Groove — OFFGRID Audio 0.9.2 recognition research beta

Development build; interface and creative functions unchanged from 0.9.1.
Two native multi-resolution classifiers combine stereo covariance, spectral bands,
short and long attack/tail profiles with legacy confidence. Validation-only class
calibration; 8-bit numeric weights, no original sample assets. Exploratory
continuous-window and texture models were evaluated but not shipped. All metrics
are weak-label real-recording benchmarks, not certified instrument accuracy.
See `training/recognition_metrics_092.json` for the common-test comparison and
`training/audio_metrics_092.json` for real mix regression.

## Features carried forward from 0.9.1
- Recurring rhythm families (conga, bongo, shaker) using aggregate onset, relative energy and timing statistics; generation uses only the loaded one-shot.
- Recognition ensemble selected using a source-recording validation split; see training/recognition_metrics_091.json. These tests are controlled mixtures with known real sources, not a fully independent commercial-loop benchmark.
- Structural grid lock, event-based region editing with linked stereo fades, exact bypass, precision and deep residual attenuation. Deep removal is not guaranteed to isolate fully overlapping instruments. Existing spectral mask retained; source separation remains beta.
- Separate manual RE-GROOVE, groove editing and one-shot pattern generation; compact detected lanes, monitor-only solo/mute, output playback position, WAV export and individual hit external drag. FL Studio behavior requires host testing.

## Build
CMake 3.22+ and JUCE 8.0.6. For portable DSP only: cmake -S . -B build -DGROOVE_ENGINE_ONLY=ON, then cmake --build build and ctest --test-dir build. macOS CI verifies arm64 plug-ins and packages a non-notarized beta. Do not bypass macOS security on unknown installers. Developer ID notarization requires credentials.
