# TG-0914-REG-OTHERS-001
Status: proposed, not executed. Baseline development-0.9.13 c7345cd65cf9281f579f519ecf6a07ef18c5991f.
Fixture: tests/fixtures/audio/tg-0914/others/fhg_tops_127_conga_top.wav. User-reported event 239.4 ms / 1.3; verify grid origin and sample position before annotation.
Record SHA256, sample rate, channels, duration, BPM, commit, detection/separation settings and Protect Others. Preserve original WAV.
## Cases
OTH-001 original/bypass; 002 auto detection (hits/classes/confidence); 003 Others solo; 004 Precision removal; 005 Deep Remove; 006 Protect Others on; 007 off; 008 Conga/Bongo isolation; 009 event window before/after 239.4 ms; 010 delta listening; 011 stem reconstruction where applicable; 012 exact-null/bypass/zero-residual existing contracts.
Measure RMS and band energy, residual attenuation dB, temporal/spectral similarity, attack/tail retention, legitimate-event loss, stereo differences. Annotate duplicate leakage, legitimate tails, layering and independent/unknown content. Use controlled mixtures with known stems for objective attribution; real loop alone cannot establish ground truth. Compare baseline and candidate at identical settings. No universal attenuation threshold until baseline. Preserve legitimate audio and existing protected tests; no DSP changes authorized.
