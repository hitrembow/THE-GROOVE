# TG-0914-DESIGN-SRP-001
Status: conceptual read-only prototype, not implemented. No changes to Deep Remove or audio.
A duplicated residual: temporal coincidence, high-confidence hit, spectral/envelope similarity and relative level; candidate for future selective attenuation only after validation.
B legitimate tail: decay, resonance, reverb; preserve.
C intentional layering: independent simultaneous sources; preserve independent material.
D independent/unknown: earcandy, textures, FX, uncertain attribution; preserve by default.
Conceptual input ResidualAnalysisInput: originalAudio, residualAudio, estimatedStems, detectedHits, sampleRate, analysisConfig.
Output ResidualAnalysisReport: regions with start/end sample, class A/B/C/D, confidence, relatedHitId, relativeLevelDb, spectralSimilarity, temporalSimilarity, rationale, recommendedAction.
Offline analysis only; report regions and uncertainty, no sample changes. Inspector/exportable report before any product UI. Gate/compressor is a possible future gain-control stage, not classifier; attack/hold/release/hysteresis/max reduction must be calibrated. No fixed universal threshold. Validate with TG-0914-REG-OTHERS-001 and known-stem mixtures. Preserve existing protected components.
