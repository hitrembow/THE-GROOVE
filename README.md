# The Groove — OFFGRID Audio 0.9.9 development beta

Private experimental beta based on 0.9.2, with grouped separation and simplified
editing taxonomy, kick evidence, separate main/ghost clap/snare lanes, and
Generate reference transfer. New trained numerical weights use approved real
recordings; no audio assets included. Old 0.9.2 remains unchanged on its branch.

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
