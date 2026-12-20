# The Groove — OFFGRID Audio 0.9.1 development beta
Native sample editor for macOS Apple Silicon (VST3 and AU). Independent GROOVE, RE-GROOVE and GENERATE workspaces. Audio analysis and rhythm statistics use authorized real recordings. No private WAV sources are in the repository.

## 0.9.1
- Recurring rhythm families (conga, bongo, shaker) using aggregate onset, relative energy and timing statistics; generation uses only the loaded one-shot.
- Recognition ensemble selected using a source-recording validation split; see training/recognition_metrics_091.json. These tests are controlled mixtures with known real sources, not a fully independent commercial-loop benchmark.
- Structural grid lock, event-based region editing with linked stereo fades, exact bypass, precision and deep residual attenuation. Deep removal is not guaranteed to isolate fully overlapping instruments. Existing spectral mask retained; source separation remains beta.
- Separate manual RE-GROOVE, groove editing and one-shot pattern generation; compact detected lanes, monitor-only solo/mute, output playback position, WAV export and individual hit external drag. FL Studio behavior requires host testing.

## Build
CMake 3.22+ and JUCE 8.0.6. For portable DSP only: cmake -S . -B build -DGROOVE_ENGINE_ONLY=ON, then cmake --build build and ctest --test-dir build. macOS CI verifies arm64 plug-ins and packages a non-notarized beta. Do not bypass macOS security on unknown installers. Developer ID notarization requires credentials.
