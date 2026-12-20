# The Groove — OFFGRID Audio 0.9.0 development beta

macOS Apple Silicon VST3 and AU. Retains the 0.8 conservative stereo-linked separation estimator because two newer mask models did not pass the held-out mixture validation gate. The 0.9 family recognition model was trained using processed real recordings: pitch, EQ and filters, saturation, dynamics, reverberation, delays and real-source mixes. 0.8 hat subtype recognition remains. New micro-onset detector supplements weaker rolls; posterior labels are estimates.

## Workflow
- Load a loop (up to 30 seconds). Wait for analysis. Groove tab shows original and adjusted hits; select APPLY TO for separate timing when a reliable stem exists.
- Isolated edit estimates stems, preserves unassigned audio, and edits using the difference between original and modified stems. Smart Remove uses existing instrument-group remove controls, removal intensity, optional confidence protection and delta audition. Mixer has selected-class level, mute and solo/extract. It cannot guarantee exact separation.
- RE-GROOVE Manual: choose exact detected class, Build Pattern; move/add/remove/lock events. Pattern Transfer: load reference, choose reference class (or All for isolated loop), load one-shot, build. Generate: chooses a new rhythmic pattern using aggregate statistics from 439 labelled source loops where available; sparse classes use rhythm rules (never generated drum audio). Add one-shots to alternate voices. Shift-click add, right-click remove, double-click lock, alt-drag velocity. Undo/redo for pattern edits.
- The Glue is optional stereo-linked gentle bus gain reduction, not a clone of any hardware or proprietary plugin. Render uses adaptive pre-onset crossfades, one-shot endpoint fades, and peak-only global gain trim if needed; not a guarantee of artifact-free audio.
- Preview, Original, Export WAV and drag the final rendered WAV into FL Studio. Delta is audition only. 24-bit WAV output.
- Source/target BPM must be checked. Separation currently tested at conventional sample rates 32–64 kHz. No reliable stem = original retained. No embedded source WAVs.

## Validation
See training/real_metrics_09.json. The exploratory evaluation was performed before environment reset; final recovered candidate retains only the fully recovered processed family weights. Hat subtype classifier and separation estimator remain 0.8. The 95% target has not been reached or certified. Structural tests and CI host load/installer validation are distinct from acoustic evaluation. Package is ad hoc signed and not notarized. FL Studio drag/DAW workflow and subjective sound quality need testing on target Mac.
