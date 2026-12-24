# The Groove — OFFGRID Audio 0.9.13 development beta

Private experimental beta based on 0.9.2, with grouped separation and simplified
editing taxonomy, kick evidence, separate main/ghost clap/snare lanes, and
Generate reference transfer. New trained numerical weights use approved real
recordings; no audio assets included. Old 0.9.2 remains unchanged on its branch.

0.9.12 adds the offline real-source Adaptive Engine, hard-example recombination and contextual multi-label detection; see ADAPTIVE_0102.md and training/metrics_0102.json for measured gains and known regressions.

0.9.11 introduces editable residuals, contextual movement, aggressive Deep Remove, tempo sync and direct editing; see CONTEXT_0101.md. 0.9.10 was an atomic-event hotfix. Each detected attack owns immutable source-space bounds for movement, duplication, deletion and one-shot export. See REGIONS_0100.md for the precise scope and limits.

See EXPERIMENTS_099.md and training/metrics_099.json for test scope, known
limitations and the actual measured results. Accuracy on superposed percussion
is not yet the 95% target. Use Auto detection or explicitly choose Top loop
(no kick) when the input contains no kick. Full drums permits dedicated
recognition but does not force any marker.

## Build
CMake 3.22+ and JUCE 8.0.6. For portable DSP only: cmake -S . -B build
-DGROOVE_ENGINE_ONLY=ON, then cmake --build build and ctest --test-dir build.
macOS CI builds arm64 VST3/AU and validates an explicitly non-notarized
development installer. Does not alter system security; Apple Developer ID
notarization requires real certificates.

0.9.13 adds the producer-confirmed Conga / Bongo only fallback. See KNOWN_HAND_0103.md; the automatic 0.9.12 path is unchanged.

Bass/Sub overlays identify time regions, not isolated audio. Bass mute is
unavailable until a reliable isolated stem exists; the saved toggle is retained
without affecting playback or exports.

For private real-audio diagnostics, build `groove_cli` and run
`build/groove_cli --instrument-diagnostics "/path/to/loop.wav" 127 > diagnostics.csv`.
The CSV reports raw and grouped-isolated hits and Bass/Sub regions. Residual-slot
hits are intentionally unclassified; scores and regions are estimates, not ground
truth. The command accepts mono/stereo PCM16/24/32 or float32 WAVs up to 60 s;
the separation path requires 32–64 kHz. It does not upload the input.
Raw and isolated hits are separate detections. An unambiguous one-to-one match
within 8 ms can add a raw subtype to a compatible HandDrum, Shaker or Tom
estimate, with confidence capped at the lower estimate. Editable classes and
audio ownership stay unchanged. Residual attacks remain Unknown, including
hidden classes such as Timbale. The subtype is diagnostic metadata and is not
stored in existing project sessions.
