# TG-0914 detection diagnostics

Opt-in counters only; no thresholds, weights or detection decisions changed.
CLI: groove_cli --detect-default --diagnostics (or --detect --diagnostics).
Binary PCM stdin/stdout unchanged; one JSON record per detection input on stderr.
Counters reset per call. framesAnalyzed counts spectral frames, including silence;
global/local/nonpeak/empty counters count first rejection per frame.
minSeparationConflicts partitions into rejectedMinSeparation and replacedPreviousHit.
acceptedNearReattack counts final adjacent gaps 30–89 ms inclusive, not proven false hits.
finalHits counts final sorted output.

Normal minimum spacing is 28 ms (Hats 20 ms); micro 13 ms.
Spectral flux can accept tail fluctuations beyond spacing. recogniseAt can lose
tail evidence when next onset truncates the window below 80 ms. Hat/shaker
confusion and bass/conga confusion require real corpus validation; no model changes.
CTest compares all Hit fields with diagnostics on/off across synthetic fixtures,
not a historical golden baseline or a real-audio accuracy benchmark.

Verification:
```sh
cmake -S . -B build-benchmark -DGROOVE_ENGINE_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-benchmark --config Release --parallel
ctest --test-dir build-benchmark -C Release --output-on-failure
```
