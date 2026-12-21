# 0.9.3 recognition research — not a release

Baseline: private commit 66560175ccd31250d50a98a5c8a3139a9730937a (0.9.2). No default recogniseAt() / editing / separation behavior has changed. recogniseAt093Experimental() is a research-only entry point. Neither a Mac installer nor a blind natural-loop F1 has been validated.

## Corpus and protocol

- 1,003 source recordings indexed and used; 804 deduplicated existing recordings, 199 new weak-labelled family/confuser recordings (59 shaker loops, 58 tambourine loops, 49 acoustically plausible generic-hat one-shots and 33 snare one-shots). 14 suspicious hat-labelled recordings and 50 unknown percussion one-shots require manual review; 121 Organic Top mixed loops supply 349 unlabeled, quieter context windows with negative labels masked. No original audio is in this repository.
- 764 train / 72 epoch validation / 85 calibration / 82 diagnostic test recordings. Exact normalized PCM duplicates removed by the earlier audit; source groups disjoint where possible, not a fully pack-disjoint test; near-duplicate perceptual clustering still pending. The 120 Tech House tops/fills pack is completely reserved, but no verified event annotations are available yet. Prior 0.9.2 training may have included recordings now used in the diagnostic test.
- C++ detector used with Auto, sensitivity 65, micro true. This is the same detection function but not the exact default GUI configuration. Full 480 ms context preserves later evidence. 17,309 extracted candidate events, not verified annotated transients. Rendered real-source augmentations: filtering, saturation, convolution reverb using generated impulse responses (not generated drum sounds), delay, mild pitch, dynamics, stereo width, layer overlap and limited windows. No synthesized percussion sources.
- 20,000 training windows, 1,600 validation, 1,600 calibration, 2,000 diagnostic test. Family hats are positive for open and closed, generic hats mask subtype negatives. Unlabelled background masks negatives. Rare or insufficient source groups not evaluated. Kick, tom, crash, rimshot, clave and cowbell remain on 0.9.2 at runtime; timbales secondary.
- Evaluation is multilabel event-family/subtype, with ground truth from weak source labels and known inserted layers; not natural mixed-loop transcription, not separation accuracy or blind F1. The repeated test is diagnostic. Validation and calibration chose thresholds/models. No test tuning for the guarded combination.

## Results (compiled diagnostic test; F1 %)

| Instrument | 0.9.2 | Transfer candidate | Guarded decision |
|---|---:|---:|---:|
| Open hat | 86.0 | 90.1 | 86.0 |
| Closed hat | 62.9 | 70.3 | 70.3 |
| Hat family | 73.8 | 88.1 | 88.1 |
| Shaker | 72.6 | 74.3 | 72.6 |
| Clap | 81.8 | 84.4 | 84.4 |
| Snare | 80.8 | 74.8 | 80.8 |
| Conga | 65.9 | 75.5 | 75.5 |
| Bongo | 81.1 | 78.9 | 81.1 |
| Mean F1 (8 overlapping family/subtype labels) | 75.62 | 79.55 | 79.85 |

Guarded decision uses transfer only where both validation and calibration beat baseline by at least 2 points: ClosedHat, HiHat family, Clap, Conga. It is an offline decision comparison, not wired to the plugin. Snare, shaker, bongo and open hat keep default 0.9.2. Candidate transfer mean absolute C++ vs Python probability deviation 0.00361, raw diagnostic ECE 0.0457; neither proves calibration on truly independent loops. The from-scratch model averaged ~70% and is rejected as a replacement. Conditional high-band boosted subtype model AUC 0.804, 92.4% accuracy on the 22.7% it commits to; not sufficient coverage.

## Reproduce privately

Set GROOVE093_MANIFEST to the audit JSON (private, never commit it). The local recordings are in recovered/ and upload/. Install CMake and NumPy/SciPy/scikit-learn as needed.

    cmake -S . -B /private/research093/build -DGROOVE_ENGINE_ONLY=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build /private/research093/build --target groove_cli
    cp /private/research093/build/groove_cli /private/research093/groove_cli
    OPENBLAS_NUM_THREADS=3 python training/recognition093.py /private/corpus /private/research093
    python training/evaluate093.py /private/research093
    python training/conditional093.py /private/research093
    python training/transfer093.py /private/research093 src
    python training/export093.py /private/research093 src
    cmake --build /private/research093/build --target groove_cli
    cp /private/research093/build/groove_cli /private/research093/groove_cli093
    python training/validate093_cpp.py /private/research093

The C++ experimental path exports the primary and transfer weights, not the conditional tree model. Structural tests passed with g++ 14 (CMake unavailable in local environment). Next: manual or aligned stem labels for 30–50 original loops; truly independent data and onset evaluation; optimize weak classes with explicitly labelled isolated sounds from different packs. No release promotion, no claims of new separation quality.
