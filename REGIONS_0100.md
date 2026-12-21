# The Groove 0.9.10 — atomic event hotfix

The user reported that dragging one Conga / Bongo hit could move the
attack separately from the release. In 0.9.9 a flux/decay candidate became a
second independent marker. The renderer and one-shot exporter each recalculated
their own cut from the next marker (including a 900 ms export cap).

0.9.10 preserves the 0.9.9 recognition/separation weights and adds an event
region layer after grouping. It checks per-stem broadband and high-frequency
attack evidence against the existing decay, with longer body integration for
low resonant drums, then forms immutable source-space begin/end/fade metadata.
The onset timeline, manual editing, swing, snap, duplicate, delete, undo and
one-shot export share the region. Genuine overlapping same-family attacks
share a complementary stereo-linked boundary taper; they are not perfectly
separable source signals. A natural decay is retained to the last active
envelope cell before a confirmed retrigger, without a 900 ms cap. If the file
itself cuts an event, a short output-only edge taper is used. There is no
advanced split tool. Shift-add is intentionally disabled for isolated regions.
Unsupported / Others markers cannot move audio. UI hit rectangles show duration
rather than a fixed marker width and share a single identity at a loop wrap.

The release is a targeted bug fix, not a retrained classifier. Strong reverb,
delay, same-family overlap and source-estimation leakage can still cause
incorrect grouping or leave material in the unassigned residual. The
conservative reattack rule can also merge some quiet or overlapping actual
hits. Precision/Deep Remove retain their existing render logic; canonical event
metadata is used by the shared analysis. User FL Studio drag/monitoring and
musical listening must be verified on a real Mac.

Recorded source diagnostic: actual authorized one-shots, individually placed
or repeated at 65/115 ms and 75% gain, at 44.1/48 kHz. Original known onsets were
seeded alongside raw detector candidates to stress region grouping, not to
measure recognition accuracy. Thresholds adjusted on this diagnostic, so
results are post-hoc and not a blind test. No WAV or derived audio distributed.
See training/metrics_0100_regions.json. All seven editing families included,
including the Clap / Snare ghost lane tested with real clap/snare recordings.
Conga/Bongo: correct region count 14/14 singles and 14/14 pairs, second onset
within 18 ms 14/14. Remaining false splits/merges are particularly important
for clap, ghost and shaker. No 95% or phase-perfect claim.
