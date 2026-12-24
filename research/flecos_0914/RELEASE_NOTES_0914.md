# THE GROOVE 0.9.14 — estado y notas de envío (hasta 60752ac)

Rama `feature/tg-0914-bass-beta`. Documento para revisión previa al envío a pruebas en macOS.
Detalle y cifras en `research/flecos_0914/REPORT.md`, `research/synth_ab/REPORT.md` y `research/vcsl_cc0/REPORT.md`.

## 1. Estado técnico verificado
| Área | Estado | Evidencia |
|---|---|---|
| Build/CTest (Linux, cmake+ninja, `GROOVE_ENGINE_ONLY=ON`) | **9/9** en verde | sesión de 60752ac |
| Tests aislados `research/` | **30/30** (vcsl_cc0 11, local_bank 9, synth_ab 7, flecos_0914 3) | `unittest discover` por carpeta |
| Puente raw→isolated ±8 ms | Activo desde 9e77dac | `inheritRawClassification`; test en `detect_diagnostics_tests.cpp` |
| `tonalLowGuard` (60752ac) | Elimina etiquetas Conga/Bongo/HandDrum en **6 tonos graves puros** (16 raw + 1 aislada → 0). Kick sin cambios (sub45/sub55h/808 siguen Kick). **0 cambios en los 167 WAV VCSL CC0.** | Medido sintético + VCSL; **pendiente validar con bajos reales locales** |
| Ventana de supresión one-shot | Ampliada de 30–89 ms a **30–150 ms** (120 ms → 1 hit; 220 ms → 2 hits). Solo contexto `IsolatedOneShot` (< 2 s, opt-in); loops sin cambios | Caso nuevo en `DetectDiagnosticsTests` |
| Diagnóstico de onsets | `groove_cli --onset-reject` y `DetectDiagnostics::rejectedOnsets` añadidos (sin cambiar hits) | Ghost: 71/71 fallos son de onset (umbral local), no de etiqueta |
| Umbral del detector para ghosts | **No modificado / descartado**: relajar a 0,9 recupera 14/86 ghosts y añade +32 detecciones en 45 hats/shakers/cabasa reales | `local_threshold_sweep.json` |
| Recall raw ghost / overlap_layer | 0,17 / 0,08 (límite conocido); isolated 0,74 / 0,83 | `ghost_overlap_diag.json` |
| Error temporal mediano (loops sintéticos) | raw 1,05 ms, isolated 1,43 ms (< 3 ms) | solo medición de tiempo, no clasificación |
| Experimento A/B sintético (81a4db3) | **Modelo B descartado**: macro-F1 0,217 vs 0,301 (A) y 0,323 (baseline); abstención 72 % vs 47 % (A); IC bootstrap de B−A incluye 0. Ningún modelo sintético promovido | `research/synth_ab/REPORT.md` |

Guardrails intactos en toda la rama de este trabajo: `processBlock()`, Deep Remove, exact-null, bypass, zero-residual,
`EventRegions.cpp`, persistencia 2 WAV/.flp y pesos/umbrales actuales; `Plugin.cpp` y `CMakeLists.txt` sin cambios.

## 2. Limitaciones conocidas del paquete 0.9.14
- **BASS MUTE N/A** desactivado temporalmente por falta de stem fiable: se conserva el `bassSubMuted` guardado, sin efecto en
  reproducción/exportación ni en kick/tom (README, `Plugin.cpp`).
- **Shift+LOAD ONE-SHOT en GENERATE** es opt-in experimental (< 2 s). La ampliación a 30–150 ms de reataques > 90 ms está
  cubierta por test de motor, **pendiente de prueba en FL Studio**. Reataques > 150 ms (p. ej. rolls) se conservan como eventos.
- El **selector en GENERATE** limita las etiquetas visibles a las 2 configuradas (dato aportado por el mantenedor; no re-verificado en esta auditoría).
- `tonalLowGuard` solo cubre graves puros/armónicos sin ruido de golpe; bajos reales densos pueden no activarla (conservador: quedan como antes).
- Recall raw de ghost/overlap limitado por el umbral local del detector; la vía segura es el stage `isolated`.
- Las métricas de clasificación VCSL no son independientes por sesión y el set `eval_timing` sintético no puntúa clasificación.

## 3. Pendiente de validación en Mac
1. CSV de `RARE_Bongo_pattern_104_WET_loop.wav` con `groove_cli --instrument-diagnostics` y/o `eval_ab_local.py loop`.
2. Prueba en FL Studio de la build arm64 (incluye Shift+LOAD ONE-SHOT con reataques > 90 ms).
3. Evaluación sobre el banco local real (~1.000 muestras) con `research/synth_ab/eval_ab_local.py bank` y `research/local_bank`,
   sin subir audio al repo.
4. Disparo manual por el usuario de `macOS plugin build` / `macOS plugins smoke build` (`workflow_dispatch`); los commits llevan `[skip ci]`.

## 4. Higiene
- Revisados `research/flecos_0914/REPORT.md`, `research/synth_ab/REPORT.md` y `research/vcsl_cc0/REPORT.md`: sin rutas locales
  sensibles (solo marcadores `/ruta/...` y rutas relativas del repo), sin WAV incluidos ni secretos.
- Los WAV y datos generados están en carpetas `data/` con `.gitignore`; no hay audio pesado ni pesos no validados en el repo.
- `parallel_validation`, `secret_scanning` y `gh-advisory-database` no estuvieron disponibles: el escaneo de secretos fue manual (grep).
