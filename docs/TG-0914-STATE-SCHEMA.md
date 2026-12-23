# TG-0914 — Proposed session state schema

Status: technical draft, not implemented or validated. Base: bb94d37cd88e3e3382157430529c1e57fbc22e99. See TG-0914-STATE-DIAGNOSIS.md. No DSP changes are proposed.

## Wire format

All integers are little-endian, fixed-width; floats are IEEE 754. No native struct dumps, padding, pointers or platform-dependent sizes. The first 13 bytes retain the existing JUCE representation exactly:

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | u32 | Legacy magic 0x54473131 |
| 4 | i32 | View preference (0–2) |
| 8 | i32 | Move preference (0–2) |
| 12 | u8 | Sync (0 or 1) |

A record of exactly 13 bytes is legacy: restore preferences and an empty session, without inheriting audio from a previous project. New records append a 20-byte extension header at offset 13: ASCII TGST (4 bytes), major u16 (1), minor u16 (0), total extension payload length u64, block count u32. Length excludes the extension header. Each block has a 20-byte header: ASCII tag (4), block version u16 (1), flags u16 (bit 0 = required, other bits reserved), payload length u64, CRC32 u32 (IEEE polynomial, over payload only). Blocks follow without padding. Unknown optional blocks may be skipped after bounds and checksum checks; unknown required blocks or unsupported major versions reject the extension. Reject duplicate known blocks, trailing bytes, unsupported versions of required blocks and inconsistent lengths.

## Blocks (version 1)

WAVE: required for a nonempty session. u64 byte count followed by embedded RIFF/WAVE bytes representing the original loaded audio, independent of source path. Decode and validate the supported format, channels, sample rate and frame count before publication. No external file dependency. Preserve the decoded source samples losslessly; if re-encoding is necessary, use lossless float PCM for internal float buffers.

MARK: u32 count followed by records of u64 stable marker ID, u64 source frame index, u32 instrument ID, f32 velocity, f32 confidence, u32 flags. Frame coordinates refer to the original source sample rate. IDs must be unique; coordinates must be within source bounds; numeric values must be finite. Persist edited positions, classifications and deletion/enable state, not just detector output. Exact instrument and flag mappings must be frozen against Plugin.cpp before implementation.

STEM: u32 count followed by records of u64 stable stem ID, u32 instrument ID, u32 flags, u32 channels, u64 frame count, u64 audio byte count, then planar f32 samples in channel order. Audio byte count must equal channels * frames * 4 using checked arithmetic. Preserve the actual edited audio, including residual/Other stems and removed or muted state, without rerunning separation. All stem audio uses source sample rate; any nonaligned representation requires an explicit future schema version. Persist additional per-stem edit metadata in SESS keyed by stem ID.

SESS: required for version 1. UTF-8 JSON object encoded as u32 byte length followed by exactly that many bytes. Include explicit empty-session flag, source display name, source sample rate and frame count, current mode, detection selection, edit settings, tempo/grid/swing settings, selections by stable IDs, stem edit metadata and any other persistent session controls identified in the source audit. Persist user settings, not transient playback position, worker handles or UI pointers. Define stable keys, types, enum mappings, defaults and ranges against the actual source before coding; the names above are conceptual, not claims about existing members. Legacy preferences remain authoritative for view/move/sync. For an empty session omit WAVE/MARK/STEM; otherwise require all four blocks.

## Validation and resource limits

Proposed initial limits: total state 256 MiB, WAVE 128 MiB, SESS 1 MiB, 64 blocks, 32 stems, 100000 markers, 8 channels, sample rate 8000–384000 Hz. Apply both encoded and aggregate decoded allocation limits (256 MiB decoded audio) before allocation, including temporary copies. Check every addition/multiplication, remaining byte count, JSON depth and numeric range; reject invalid references, nonfinite samples and incompatible dimensions. These limits are draft policy and require review against actual supported loop sizes and host limits. Never truncate silently. Invalid or unsupported extension leaves the currently published state untouched; do not partially apply its preferences or audio. A valid legacy-only record remains supported.

## Ownership and threading

Processor owns one session snapshot per instance; Editor is a view/controller, never the sole owner. Use immutable snapshots and a short per-instance synchronization boundary for acquiring/publishing snapshot references. Perform decoding, copying, encoding and validation outside the publication lock and outside processBlock. Avoid global session data and shared mutable audio buffers. Existing preference persistence may remain global only where already intended; session state must never be global.

Every committed user edit publishes a coherent snapshot before the next host save; do not rely on Editor destruction or asynchronous timer polling. getStateInformation captures a single consistent snapshot and serializes it without holding the publication lock. setStateInformation validates a complete candidate before atomic publication. Restore must work with no Editor open; an existing Editor observes a generation change on the message thread and refreshes without overwriting restored state. New Editors hydrate from the processor snapshot. Increment a per-instance generation on restore/source replacement and reject worker results whose generation or job token is stale. Cancel/join workers outside publication locks; never capture a destroyed Editor in callbacks. Define lifetime-safe notification and destruction ordering before implementation. Do not add locks, allocation, serialization or state decoding to processBlock.

## Acceptance plan (not executed)

Verify legacy 13-byte restore; close/reopen Editor without loss; host save/reload with original WAV deleted; exact sample and marker round trip after edits; empty session restore; independent instances; save during worker activity; restore during worker activity; malformed/truncated/oversized state; unknown optional/required blocks; stale job rejection. Check existing bypass, exact-null, Deep Remove, zero-residual, separateAdaptive0102 and KnownHandTests unchanged. No builds, tests or workflows are part of this documentation task.
