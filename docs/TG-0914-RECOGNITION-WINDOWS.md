# TG-0914 recognition window diagnostics

Offline CLI mode: groove_cli --compare-windows [--detect-default].
Input is the existing 44.1 kHz planar stereo float PCM protocol. Output is
JSONL on stdout in this new mode only, one record per input, including empty
events. Default detection is micro (65); optional normal is 55.
Each detected onset is evaluated on the original audio with next onset (or EOF)
and with EOF explicitly supplied. This is a one-shot counterfactual, not a
recommended loop classifier. Internal feature extraction still has its own limits.
Arrays follow modelClasses: OpenHat, ClosedHat, HiHat, Shaker, Clap, Snare,
Conga, Bongo, Timbale, Kick, Tom, Crash, Rimshot, Clave, Cowbell.
familyBlend includes kick specialist; subtypeStage includes tail gating;
candidateStage includes 091 blend; finalStage includes 092 blend.
closed is the raw subtype sigmoid; observesTail and tailRatio expose gating.
topRejected and congaRejected are threshold comparisons, not a new rejection
model. No Bass class or new weights. Folder labels must be supplied externally.
The previous benchmark slices audio before --presence; this mode uses original
audio and explicit onset/end, so absolute scores need not match that benchmark.
No real WAV results or build validation claimed.
