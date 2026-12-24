# VCSL CC0: investigación aislada

**Resultado: no hay modelo ni etiqueta aptos para promoción.** No se han validado
los objetivos de congas/bongos >=95%, timing <3 ms, ghost notes ni reducción de
falsos positivos de hi-hat/shaker. No modificar producción a partir de este
experimento.

## Datos y licencia

Fuente: [VCSL](https://github.com/sgossner/VCSL), revisión fija
`c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e`.
El [LICENSE](https://github.com/sgossner/VCSL/blob/c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e/LICENSE)
y el README de esa revisión declaran CC0-1.0; la auditoría del árbol completo no
encontró otros archivos de licencia/README. Se incluyen solo WAV de las carpetas
explícitas de `common.py`. `prepare.py` rechaza un árbol truncado, cambios en
esos blobs o documentos de licencia/procedencia adicionales, y verifica tamaño
y blob Git de cada WAV. `manifest.csv` conserva SHA-256, frecuencia y metadatos;
articulación/velocidad son inferencias del nombre, vacías cuando no se reconocen.
No se versiona audio.

| Clase | WAV |
|---|---:|
| conga | 34 |
| bongo | 28 |
| shaker | 24 |
| darbuka | 20 |
| agogo | 15 |
| hi-hat | 15 |
| cowbell | 13 |
| claves | 12 |
| cabasa | 6 |
| **Total** | **167** |

No se encontró timbal en la selección. Los 28 bongo y 34 conga pertenecen
respectivamente a una única carpeta-fuente. No hay información suficiente para
probar independencia entre grabaciones de una misma carpeta: el split conservador
no separa esa carpeta. Agrupa además SHA-256 idénticos y similitud por correlación
de los primeros 150 ms alineados al 10% del pico (`abs >= 0.995`), incluyendo
relaciones transitivas. Se encontraron 0 duplicados exactos y 0 enlaces
intercarpeta por similitud. Esta huella parcial puede pasar por alto duplicados o
variaciones: no demuestra ausencia absoluta de fuga.

## Experimento ejecutado

El split determinista por grupos coloca bongo (28) y darbuka (20) en test,
agogo (15) y dos shakers en validación; train contiene cabasa (6), claves (12),
conga (34), cowbell (13), hi-hat (15) y shaker (22). Nunca se entrenan mezclas
sintéticas. El candidato es un clasificador experimental de centroides con
características espectrales y de envolvente: no detecta onsets ni tiene opción de
rechazo. **No se entrenó con bongo ni darbuka**: sus resultados en esas clases
no son una evaluación de un modelo entrenado para ellas.

`evaluation.json` incluye matriz y precision/recall/F1 por clase; cero con soporte
cero significa *no medible*, no un resultado validado. En este test exploratorio
de 48 one-shots, baseline predijo bongo en 1/28 bongos y 3/20 darbukas
(precision 0.25, recall 0.0357, F1 0.0625); etiquetó 27/28 bongos como conga.
El candidato no dispone de clase bongo y su recall es 0. No hay congas,
hi-hats ni shakers en test: el contador de falsos positivos de hats/shakers es
0/0, **no una tasa de cero**. Se necesitan más fuentes independientes por
instrumento antes de valorar generalización y los umbrales solicitados.

Baseline usa `groove_cli --presence` sobre el WAV completo; el candidato alinea
su ventana al primer ataque estimado. Son métodos y ventanas distintos y las
cifras no demuestran superioridad. El SHA-256 del ejecutable utilizado figura en
`evaluation.json`; su procedencia de compilación no fue verificada
independientemente. Para una comparación concluyente debe compilarse el baseline
desde una revisión conocida y normalizar/documentar las ventanas. El remuestreo
lineal experimental carece de filtro antialias, otra limitación importante para
hi-hats y shakers.

`candidate_taxonomy.json` deja agogo, cabasa, claves, cowbell, darbuka y timbal
en observación: ninguna clase tiene evidencia suficiente. La regla automática
exige fuentes train/test distintas, al menos 5 positivos y negativos en test,
y precision, recall y F1 >=0.80; una sola fuente independiente de test no
garantiza generalización. No cambia UI, render ni sesiones.

## Reproducir

Python 3.12+ y el ejecutable `groove_cli` ya compilado; no se instalan paquetes.
Descarga y resultados son locales e ignorados. Los scripts fallan explícitamente
si faltan muestras, integridad o clases/particiones necesarias.

```sh
python research/vcsl_cc0/prepare.py fetch
python research/vcsl_cc0/prepare.py split
python research/vcsl_cc0/classify.py train
python research/vcsl_cc0/classify.py evaluate --baseline /ruta/groove_cli
python research/vcsl_cc0/taxonomy.py --evaluation research/vcsl_cc0/data/evaluation.json
python -m unittest discover -s research/vcsl_cc0 -p 'test_*.py'
```

La comparación de ciclos futuros requiere fuentes adicionales con licencia
comprobada y procedencia/identidad independientes; el catálogo y su agrupación
deben ampliarse y auditarse explícitamente, no dividir archivos de una carpeta
para aparentar independencia. El modelo y splits generados se guardan en `data/`.
No ajustar hiperparámetros ni selección usando test.

Para inspeccionar un WAV local independiente sin subirlo ni afirmar métricas:

```sh
python research/vcsl_cc0/loop_eval.py --input /ruta/loop.wav --bpm 127 \
  --baseline /ruta/groove_cli --model research/vcsl_cc0/data/candidate.json \
  --output research/vcsl_cc0/data/loop.csv
```

El CSV contiene diagnósticos raw/isolated del baseline y predicciones del
candidato únicamente sobre ventanas de eventos raw del baseline: no es un
detector autónomo. El candidato fuerza una clase incluso fuera de distribución;
un loop sin anotaciones no proporciona precisión, recall ni error temporal.
El candidato requiere WAV PCM entero mono/estéreo; el diagnóstico nativo admite
además float32. El WAV del usuario debe ser independiente del entrenamiento.

## Timing y ghost notes

Para evitar confundir inicio del archivo con onset acústico, se requieren
anotaciones humanas verificadas de fuentes de test en CSV con cabecera
`ruta_relativa,onset_frame,verified` y `verified=yes`; el frame usa el sample
rate del WAV original. No se dispone aún de esas anotaciones; por tanto no se
generó ningún resultado temporal. Con al menos dos WAV anotados:

```sh
python research/vcsl_cc0/timing.py create --annotations /ruta/onsets_verificados.csv
python research/vcsl_cc0/timing.py evaluate \
  --mixture research/vcsl_cc0/data/eval_timing/mixture.wav \
  --truth research/vcsl_cc0/data/eval_timing/ground_truth.csv \
  --baseline /ruta/groove_cli
```

El generador produce capas con offsets de 30 ms y eventos atenuados de prueba;
solo sirven para evaluación, nunca para entrenar. El CSV opcional
`--candidate-onsets` contiene `onset_frame` en 44.1 kHz. La evaluación empareja
eventos por distancia, greedy 1:1 con tolerancia de 50 ms; puede subcontar en
solapes ambiguos. Informa error absoluto mediano solo entre emparejados, recall
de eventos atenuados, precision y recall: un error bajo sin recall alto no
demuestra preservación de ghost notes. El baseline acepta como máximo 60 s.
