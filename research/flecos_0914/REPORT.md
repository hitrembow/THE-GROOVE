# Cierre técnico de flecos 0.9.14

Base: 81a4db3. Rama `feature/tg-0914-bass-beta`. Sin tocar `processBlock()`, Deep Remove, exact-null, bypass, zero-residual,
`EventRegions.cpp`, persistencia 2 WAV/.flp, BASS MUTE N/A, `Plugin.cpp` ni `CMakeLists.txt`. No hay audio ni pesos nuevos en el repo.

## Cambios en `src/`
| Fleco | Cambio |
|---|---|
| 1. Lows armónicos → Conga | `tonalLowGuard()` (GrooveEngine): tono sub/armónico puro (pico < 260 Hz, banda 1–2,5 kHz < −5.0 log10, planitud < −5.5). Solo retira etiquetas Conga/Bongo/HandDrum, y **después** de la regla de kick (kick intacto). Se aplica también a los candidatos aislados slots 6/7 (juzgado sobre la mezcla, no sobre el stem enmascarado, que siempre parece paso-bajo). Ventana final recortada por fin de archivo. |
| 2. Reataques one-shot > 90 ms | Ventana de supresión del contexto `IsolatedOneShot` ampliada de 30–89 ms a 30–150 ms (`oneShotReattackMinMs/MaxMs`). Solo opt-in Shift+LOAD y < 2 s; loops y detección por defecto sin cambios. |
| 3. Ghost / overlap | Diagnóstico: `DetectDiagnostics::rejectedOnsets` (muestra, puerta que rechazó, ratio y umbral necesario) y `groove_cli --onset-reject`. **El detector no cambia** (ver barrido). |
| 4. Métrica | Baseline sin cambios; B sintético sigue **descartado** (synth_ab). Sin nuevas etiquetas ni pesos. |

## Antes / después
| Métrica | Antes | Después |
|---|---|---|
| CTest | 9/9 | 9/9 (+3 casos nuevos dentro de `DetectDiagnosticsTests`: >90 ms, lows armónicos, ghost/overlap) |
| Tests aislados research | vcsl 11, local_bank 9, synth_ab 7 | igual + flecos_0914 3 (30/30) |
| Etiquetas Conga/Bongo/Hand drum sobre 6 notas graves puras (sub45…b200h) | 16 raw + 1 isolated | **0 + 0** |
| Kick en sub45 / sub55h / 808 | Kick | Kick (sin cambio) |
| 167 WAV reales VCSL CC0 (diag raw+isolated) | referencia | **0 archivos con cambios** (conga 34, bongo 28, darbuka 20, hats/shakers/cabasa 45 incl.) |
| Loops `eval_timing` raw: detecciones / emparejadas / espurias | 254 / 220 / 34 | 254 / 220 / 34 |
| Loops `eval_timing` isolated | 926 / 576 / 350 | 926 / 576 / 350 |
| Error temporal mediano raw / isolated | 1,05 / 1,43 ms | 1,05 / 1,43 ms (objetivo < 3 ms: cumple) |
| Recall raw ghost / overlap_layer | 0,17 / 0,08 | 0,17 / 0,08 (sin cambio, ver abajo) |
| Recall isolated ghost / overlap_layer | 0,74 / 0,83 | 0,74 / 0,83 |
| Reataque one-shot a 120 ms (loop ruidoso 1 s) | 2 hits (retenido) | 1 hit; a 220 ms siguen 2 |

Un primer intento aplicando la guarda al stem enmascarado perdía 1 evento real emparejado en los loops (conga muffled); se
corrigió usando la mezcla y se verificó que los loops quedan idénticos.

## Ghost notes y overlap: ¿onsets o etiquetas?
`research/flecos_0914/ghost_overlap_diag.py` (raw, tolerancia 25 ms):
| Rol | n | onset hallado | etiqueta ok | sin etiqueta | etiqueta distinta | onset fallido |
|---|---|---|---|---|---|---|
| ghost | 86 | 15 | 1 | 0 | 14 | 71 |
| overlap_layer | 12 | 1 | 0 | 0 | 1 | 11 |
| overlap_main | 12 | 9 | 4 | 0 | 5 | 3 |
| main | 492 | 185 | 39 | 11 | 135 | 307 |

- **Ghost**: 71/71 fallos son de **onset**, todos rechazados por el umbral local (mediana×2,1 + 0,7 % del flujo máximo); no es la etiqueta.
- **Overlap_layer**: 10/11 rechazados por umbral local (enmascarados por el evento mayor), 1 por separación mínima.
- **Main**: 96 sin pico de flujo (enmascarados), 113 umbral local, 98 separación mínima de 28 ms.
- Las etiquetas "distintas" son sobre instrumentos sintéticos fuera de dominio (cowbell/claves como conga): **no se puntúan**; el set solo mide onsets.

## Barrido del umbral local (`local_threshold_sweep.py`, no aplicado)
| Relajación | Ghosts recuperados (de 86) | Espurias en loops | Detecciones extra en 45 hats/shakers/cabasa reales |
|---|---|---|---|
| 0,9 | 14 | 17 | 32 |
| 0,8 | 28 | 45 | 71 |
| 0,7 | 39 | 62 | 124 |
| 0,6 | 47 | 104 | 199 |

Cada ghost recuperado cuesta falsos positivos de hats/shakers inmediatos (+0,7 extra por archivo ya con 0,9). **Veredicto: no se
cambia el umbral del detector**; el recall raw de ghost/overlap queda como límite conocido. La vía segura es el stage `isolated`
(ghost 0,74, overlap 0,83). Dejado descartado explícitamente.

## Límites honestos
- La guarda se calibró con notas sintéticas y 167 muestras reales CC0; solo cubre graves puros. Bajos reales con ruido/armónicos
  densos pueden no activarla (conservador: queda como antes). Falta validar sobre el banco local (~1.000) en Mac con `eval_ab_local.py`.
- Reataque > 150 ms (p. ej. rolls) se conserva como evento separado.
- `parallel_validation`, `secret_scanning` y `gh-advisory-database` no estuvieron disponibles; se hizo búsqueda manual de secretos.

## Acción manual del usuario
El commit lleva `[skip ci]`. Compilación/CTest en Linux con cmake+ninja: 9/9. **Para validar el plugin en macOS lanza tú
manualmente** el workflow `macOS plugin build` (o `macOS plugins smoke build`) por `workflow_dispatch`; no se disparó ninguno.

## Reproducir
```
cmake -S . -B build -G Ninja -DGROOVE_ENGINE_ONLY=ON && cmake --build build && (cd build && ctest)
python3 research/synth_ab/generate_synth_perc.py && python3 research/flecos_0914/generate_lows.py
python3 research/flecos_0914/ghost_overlap_diag.py --baseline build/groove_cli
python3 research/flecos_0914/local_threshold_sweep.py --baseline build/groove_cli
python3 -m unittest discover -s research/flecos_0914 -p 'test_*.py'
```
