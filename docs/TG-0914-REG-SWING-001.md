# TG-0914-REG-SWING-001
Status: proposed, not executed. Baseline development-0.9.13.
Presets: Straight Swing, Underground, Latin Pocket, UK Shuffle, Funky Pocket, Loose Groove, Tight Club, House 2026, Tech House Groove.
Main matrix: 9 presets x BPM 120/128/135 x swing 50/58/65/75% x intensity 0/50/100% x sample rates 44100/48000/96000 = 972 configurations. Add humanize fixed seed, grid lock, individual locks, Lock Kicks, Apply To Conga/Bongo, Hats, Shaker/Tambourine, Toms, All and combined restrictions.
Synthetic events on grid and +/-5/10/20 ms. Record original sample, expected offset, final sample; check relative timing vs reference-mode target separately. Do not assume 50% means zero offset for every preset.
Assertions: excluded events unchanged, protected isolated stems sample-identical where contract applies, intensity zero identity with no other edits, duration, loop seam, no new clipping, stereo coherence, no duplicate/lost attacks, deterministic fixed seed. Full mix need not be identical when eligible events move. Keep existing exact-null/bypass/zero-residual contracts and tests unchanged.
