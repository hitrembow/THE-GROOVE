# TG-0914-BASS-FIXTURES-001 — measured baseline profiles
49 WAVs read from BASS.zip (31, 40,540,568 bytes) and KICK+BASS.zip (18, 16,570,620 bytes). Original WAVs not uploaded. No model or DSP changes.
Method: mono mean, resample 12 kHz, Welch PSD 4096 samples; median per-file band fractions 20–80, 80–200, 200–500, 500–2000, 2000–6001 Hz. Autocorrelation 200 ms windows, 50 ms hop, active frames >10% maximum RMS, lag 24–400 samples. F0 proxy unvalidated. Crest in dB. Band medians independent.
|Group|Family|N|Band fractions|Centroid Hz|Crest dB|Periodicity|
|---|---|---:|---|---:|---:|---:|
|isolated|guitar|10|.2761,.6253,.0668,.0009,0|126.3|12.8|.769|
|isolated|sub|10|.6162,.3822,.0012,0,0|75.9|9.9|.773|
|isolated|synth|6|.4977,.4246,.0646,.0155,0|112.1|12.2|.713|
|isolated|organ|5|.4208,.1024,.3753,.0357,0|174.2|12.6|.742|
|kick+bass|guitar|5|.592,.3624,.0446,.0006,.0002|92.7|8.8|.456|
|kick+bass|sub|5|.6452,.3304,.0232,.0003,.0001|82.8|7.4|.512|
|kick+bass|synth|5|.6581,.3001,.0402,.0024,.0002|86.7|8.2|.480|
|kick+bass|organ|3|.5776,.2653,.1191,.0096,.0002|113.7|8.7|.502|
Limitations: no isolated kick/tom controls, no verified paired stems, no annotated pitch or onset ground truth; mono analysis may obscure stereo. Group differences not causal. No classification accuracy measured. Individual hashes and profiles generated separately as TG-0914-BASS-fixture-profiles.json, not uploaded here. Next: isolated kick/tom/conga controls, paired mixtures, pitch-relative harmonic trajectories and local onset/sustain features, held-out evaluation. No audio removal.