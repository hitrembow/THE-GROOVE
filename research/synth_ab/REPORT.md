# A/B aislado: real_only (A) vs real_plus_synth (B)

**Veredicto: B queda DESCARTADO.** No supera a A de forma demostrable en audio real,
ningún modelo alcanza 80 % y no hay evidencia independiente para promover nada.
No se toca producción (`src/`, `CMakeLists.txt`, tests, pesos, umbrales, etiquetas).

Métricas completas, matrices de confusión, folds y predicciones: `ab_metrics.json`.
Base: `4a774e5` (descendiente de `b111e77`). Baseline: `groove_cli` compilado con g++ desde el
árbol sin modificar (`--thresholds` = 0.56/0.58/…, SHA-256 en el JSON).

## Protocolo

- **Real**: VCSL CC0 (167 WAV). El split estricto por carpeta deja cada clase en una sola
  partición, así que **no puede puntuar clasificación** (ya documentado en `vcsl_cc0`). Se agrupa
  por *dispositivo físico* dentro de la carpeta (BongoH/BongoL, Conga/Quinto/Tumba, Cowbell1/2,
  Claves1/2/legacy, shakers legacy/Large/Small, Darbuka 1–5, hi-hat cerrado vs abierto/loose).
  3 rondas leave-one-device-out; un dispositivo nunca cruza train/val/test; test = 153 WAV
  distintos (cada WAV aparece una vez). Se comprueban hashes y huellas casi duplicadas
  (0 eliminados).
- **Límite crítico**: los dispositivos salen de las mismas sesiones VCSL → **no es
  independencia de sesión**; es una cota optimista. Falta el banco local (~1000) y
  `RARE_Bongo_pattern_104_WET_loop.wav` (no disponibles aquí).
- **A y B**: mismo extractor, mismo aumento de datos reales, mismo centroide normalizado
  (`augmented_centroid_v1`) y mismo val real. B añade 20/25/30 % de vectores sintéticos
  (equilibrados; semillas 1–3) solo en train, solo conga/bongo/shaker/hi-hat/cowbell/claves.
  Timbal se genera pero **no** entra en B (no hay clase real; sería una etiqueta nueva).
- **Calibración**: un umbral global (precisión val >0.8, máxima cobertura), idéntico para A y B.
  Los umbrales por clase del repo dejarían bongo/cowbell/hi-hat siempre `unknown` (sin val).
  Se reporta además el vecino más cercano **sin calibrar**.
- Sintéticos: stdlib, determinista (`generate_synth_perc.py`), verdad exacta
  (instrumento, golpe, onset ms/muestra, duración a −60 dB, amplitud). `eval_timing`
  (3 loops, 626 eventos: mains, ghosts ≥16 dB abajo, solapes 2–8 ms, flams) **solo** mide tiempo/solapes.

## Resultado en audio real (clases núcleo: conga, bongo, shaker, hi-hat, cowbell, claves; n=126)

| | Macro-F1 | Accuracy | Abstención | FP hat/shaker* | Hat/shaker→mano |
|---|---:|---:|---:|---:|---:|
| Baseline actual | 0.323 | 0.270 | 0.198 | 0.069 | 0.000 |
| A calibrado | 0.301 | 0.333 | 0.468 | 0.034 | 0.128 |
| B25 calibrado (media 3 semillas) | 0.217 | 0.180 | 0.722 | 0.034 | 0.154 |
| A sin calibrar | 0.394 | 0.516 | 0 | 0.126 | 0.179 |
| B25 sin calibrar (media) | 0.514 | 0.606 | 0 | 0.134 | 0.205 |

\*Fracción de muestras que no son hat/shaker asignadas a hi-hat/shaker. B20 y B30 siguen
el patrón (calibrado 0.28/0.25; sin calibrar 0.52/0.51).

- **Calibrado** (con Unknown), B es *peor*: el umbral global queda sin calibrar (`None`)
  o muy alto en varios folds y casi todo se abstiene (72 % vs 47 %).
- **Sin calibrar**, B sube macro-F1 +0.12 (sobre todo claves 0→0.55 y shaker 0.31→0.47), pero el
  IC95 % bootstrap por dispositivo (15 grupos) de B−A incluye 0 en 3/3 semillas
  (p. ej. [−0.02, 0.23]); hat/shaker→mano empeora (0.18→0.21), FP hat/shaker no mejora.
  Hi-hat sigue en F1 0.14 y cowbell ~0.1 en ambos.
- Ningún modelo llega a 0.80 de macro-F1 ni F1 ≥0.80 por clase salvo conga/bongo sin calibrar
  (A: 0.91/0.83). Las 3 semillas de B25 incumplen la regla de decisión (B20 y B30 tampoco muestran IC95 % >0).
- El baseline no puede predecir darbuka/agogo/cabasa; en la vista núcleo la comparación es justa.

**Regla** (todas las semillas, B25): IC95 % de ΔF1 >0 (calibrado y sin calibrar), F1 ≥0.80,
FP hat/shaker no peores, abstención ≤ A+5 pp. Resultado: no se cumple ninguna combinación completa.

## Tiempo y solapes (sintético, baseline sin modificar; A/B no cambian onsets)

| Etapa | Mediana abs. | P90 | <3 ms | Recall total | Mains | Ghosts | Capa solapada |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 1.05 ms | 14.4 ms | 58 % | 0.35 | 0.38 | 0.17 | 0.08 |
| isolated | 1.43 ms | 6.6 ms | 74.5 % | 0.92 | 0.96 | 0.74 | 0.83 |

La mediana cumple <3 ms (sesgo −0.7/−1.0 ms respecto al inicio de excitación sintética, tolerancia
de emparejado 25 ms). Pero la cola es larga, `raw` pierde la mayoría de ghosts/solapes y `isolated`
añade 350 detecciones sin pareja (926 vs 626 verdad). Medido en loops sintéticos: no prueba nada
sobre audio real.

## Reproducir / enchufe local (Mac, sin subir audio)

```sh
python3 research/vcsl_cc0/prepare.py fetch && python3 research/vcsl_cc0/prepare.py split
python3 research/synth_ab/generate_synth_perc.py            # data/ está ignorado por Git
python3 research/synth_ab/ab_experiment.py --baseline /ruta/groove_cli
python3 -m unittest discover -s research/synth_ab -p 'test_*.py'

# banco real (CSV: path,label,source_id,verified=yes; fuentes distintas a VCSL y entre sí)
python3 research/synth_ab/eval_ab_local.py bank --manifest banco.csv \
  [--train-manifest soporte_train.csv] [--calibration-manifest val.csv] \
  --baseline /ruta/groove_cli --proportions 0.2 0.25 0.3 --output research/synth_ab/data/bank_ab.json
python3 research/synth_ab/eval_ab_local.py loop --input /ruta/RARE_Bongo_pattern_104_WET_loop.wav \
  --bpm 104 --baseline /ruta/groove_cli [--annotations onsets.csv] --output research/synth_ab/data/rare_ab.csv
python3 research/synth_ab/eval_ab_local.py timing --baseline /ruta/groove_cli --output research/synth_ab/data/timing.json
```

`bank` rechaza hashes repetidos, similitudes con VCSL, fuentes que cruzan train/val/test y
usa la misma regla de decisión; sin `--calibration-manifest` calibra con dispositivos VCSL
reservados. `loop` sin anotaciones solo da etiquetas/abstención sobre eventos raw (sin
precisión); `--annotations onset_sample,label` añade error temporal y acierto de etiqueta.
El soporte local de `--train-manifest` entra solo en train, igual para A y B.

## Qué haría falta para reabrir B

Un test real independiente por sesión/fuente (el banco local) donde B supere a A con IC95 %
>0, ≥0.80 y sin más falsos positivos de hats/shakers. Mientras tanto, A y B siguen siendo
solo investigación; no hay etiquetas nuevas ni cambios de producción.
