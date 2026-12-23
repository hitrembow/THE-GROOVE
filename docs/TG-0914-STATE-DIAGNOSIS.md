# TG-0914 — State persistence diagnosis

Static inspection of `src/Plugin.cpp` on `feature/tg-0914-bass-beta` (source blob 5ae88200bce9b9e94deeffdf53c8dcaae796dce1).

`Processor::getStateInformation` and `Processor::setStateInformation` (lines 98–99) serialize only a 13-byte legacy record: magic `0x54473131`, view and move preferences (two integers), and sync (boolean). Restore checks the minimum length and magic, clamps the preferences, and calls `savePreferences`. No WAV, markers, edited stems or complete session settings are serialized.

The Editor owns session data and its destructor cancels and joins its worker and stops playback. Recreating the editor therefore cannot rely on the current host state record to recover that session. This is a static diagnosis, not a reproduced FL Studio test.

Future fix: processor-owned per-instance session snapshots, versioned and bounded serialization with legacy compatibility, validated restoration before publication, and stale-job rejection. Keep serialization and heavy work outside the audio callback. Validate editor recreation separately from host project save/reload and multi-instance isolation.

Documentation only. No DSP or workflow changes; no builds or tests executed.
