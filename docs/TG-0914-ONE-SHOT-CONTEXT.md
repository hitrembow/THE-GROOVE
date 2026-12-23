# TG-0914 isolated one-shot experiment

Explicit offline context only. No automatic classification by duration.
CLI: groove_cli --compare-windows --detect-default --isolated-one-shot
(or omit --detect-default for micro). Existing PCM input, JSONL output.
Baseline events remain in events; policyEvents contains retained onsets and
contextual recognition; suppressedOneShotReattacks is the count removed.
For explicitly isolated files shorter than 2 seconds, keep the first onset
and suppress later candidates 30–89 ms inclusive after the last retained onset.
This is a deliberately narrow experimental heuristic, not evidence that every
removed onset is false. Gaps outside the interval are unchanged. Never enable
on loops, rolls or multi-hit samples. Files >=2 seconds fall back to default.
RecognitionWindow::IsolatedOneShot uses EOF for short explicitly isolated
files; internal feature extraction limits remain. Long files use next onset.
No weights, thresholds, Bass rejection or plugin call sites changed.
Existing CTest target extended; real WAV evaluation and build pending.
