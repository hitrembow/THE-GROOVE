# Banco local: experimento aislado

**Estado: no ejecutado sobre el banco real.** No se facilitó una ruta accesible
al disco del usuario en este entorno. `metrics.json` solo registra este bloqueo;
no hay métricas reales ni un modelo aprobado. Se verificó el flujo con archivos
sintéticos temporales exclusivamente como prueba de software y el `groove_cli`
local existente, no como evidencia de rendimiento. FFmpeg/ffprobe no estaban
disponibles en el entorno de prueba; se ejercitó el fallback WAV PCM.

## Alcance e invariantes

El inventario recorre todos los archivos de la carpeta indicada y registra
relación de ruta, tamaño, SHA-256, carpeta, duración, frecuencia, canales,
estado de lectura y una posible etiqueta inferida **sin verificar**. No borra,
mueve ni descarta audio por duración, amplitud, silencio, WET, ruido o ausencia
de etiqueta. También registra no-audio y archivos que no puede identificar.
Los errores de lectura, formatos no reconocidos, archivos truncados o audio sin
decodificador bloquean el entrenamiento explícitamente; aparecen en el
manifiesto. Un enlace simbólico a un directorio detiene el recorrido para no
omitirlo ni recorrer silenciosamente rutas externas. Los enlaces a archivos
fuera del banco y los archivos especiales se registran como error de lectura.

El 100% de los archivos de audio decodificables se procesa completo, incluidos
los loops y archivos desconocidos. **No es posible entrenar supervisadamente
con el 100% del banco y a la vez usar esos mismos archivos como test sin fuga.**
Train, validación y test son disjuntos por grupo. Solo train aporta al modelo:
etiquetas exclusivas confirmadas y, para loops mixtos confirmados, etiquetas
positivas de presencia a nivel de archivo. Archivos sin etiqueta/fuente
verificada se reservan para diagnóstico y pseudo-etiquetas auditables; nunca son
verdad de referencia ni ejemplos supervisados. Los loops mixtos de val/test no
se convierten en verdad exclusiva. No se aplica aumento sintético.

El agrupamiento une archivos de la misma carpeta, el mismo `source_id`
verificado, SHA-256 idéntico o huellas acústicas parciales muy similares, de
forma transitiva. Luego asigna grupos de forma determinista intentando repartir
clases entre train/val/test. La huella usa muestras de la primera ventana no
silenciosa y correlación absoluta >=0.995: puede fusionar fuentes distintas y
no detecta todas las variaciones, recortes ni grabaciones compartidas. **La
independencia real depende de identificar correctamente la sesión/grabación**;
carpetas y hashes por sí solos no la demuestran. Si no existen suficientes
grupos/etiquetas confirmadas, el proceso termina con estado de insuficiencia.

El candidato experimental es un clasificador de centroides de características
espectrales/energéticas: procesa todas las ventanas de cada archivo y promedia
por duración. Los positivos verificados de un loop mixto en train se agregan a
los centroides correspondientes, como supervisión débil a nivel de archivo;
esto no acredita separación de instrumentos por evento. La calibración usa
únicamente val y se abstiene en clases sin soporte/umbral suficiente. El
baseline recibe las mismas ventanas mono y promedia sus scores por duración.
Las métricas comparan **archivos con etiqueta exclusiva verificada** de test:
precision, recall, F1, matriz y falsos positivos de hats/shakers. Un resultado
>=80% es descriptivo y no autoriza promoción ni demuestra detección temporal,
ghost notes o separación de loops mezclados. El baseline solo puede predecir
las clases enumeradas en `baseline_supported_labels`; su recall en otras clases
no es una comparación entre clasificadores de igual taxonomía. No se modifican
pesos ni código del plugin.

## Ejecución en macOS

Requiere Python 3.12+ y el ejecutable `groove_cli` compilado desde la revisión
que se quiera comparar. Para formatos distintos de WAV PCM entero, WAV float
y una conversión de tasa con antialias apropiada, instalar FFmpeg/ffprobe
(por ejemplo `brew install ffmpeg`). Sin ellos se admite WAV PCM entero mediante
`wave`; el remuestreo lineal de ese fallback no garantiza antialias. Los demás
formatos quedan registrados como bloqueados, no descartados.

Primero generar inventario y plantilla local:

```sh
python3 research/local_bank/pipeline.py --bank-dir "/ruta/a/tu/banco"
```

Revisar `research/local_bank/data/manifest.csv` y editar
`research/local_bank/data/annotations-template.csv`, sin cambiar rutas ni hashes:

- `source_id`: identidad de la sesión/grabación física; reutilizar el mismo ID
  para derivados, distintas carpetas y conversiones de la misma fuente.
  Marcar `source_verified=yes` solo cuando esté comprobada.
- `label_verified=yes` solo para etiquetas confirmadas por una persona; la
  etiqueta inferida por nombre permanece `no` hasta verificarse.
- `label_scope=exclusive` exige exactamente una etiqueta confirmada aplicable
  exclusivamente a todo el archivo. Usar `mixed` para un loop con varias
  presencias verificadas, separadas por `|`, por ejemplo `bongo|conga`;
  estas son presencias positivas, no evidencia de ausencia de otras clases.
  Si no se sabe, conservar `unknown` y `label_verified=no`.
- Usar identificadores consistentes en minúsculas, dígitos y guiones bajos,
  por ejemplo `bongo`, `conga`, `timbale`, `hand_drum`, `hi_hat`, `shaker` o
  `bass`. `unknown` se reserva para lo no verificado. El banco puede anotar
  otras clases para investigación; no se promueven etiquetas a producción.

Tras la revisión, ejecutar todo el entrenamiento/evaluación en **un comando**:

```sh
python3 research/local_bank/pipeline.py --bank-dir "/ruta/a/tu/banco" --baseline "/ruta/al/groove_cli" --annotations research/local_bank/data/annotations-template.csv
```

El archivo de métricas reales queda en `research/local_bank/data/metrics.json`;
el modelo, manifiesto, splits, predicciones de test y pseudo-etiquetas quedan en
la misma carpeta ignorada por Git. `consistency.csv` indica si un loop mixto
confirmado se usó en train. El hash del baseline y de entradas/resultados se
registra para reproducibilidad. No usar `model.json` si el último estado de
`data/metrics.json` no es `completed`: un fallo puede dejar artefactos antiguos.

La plantilla no se sobrescribe en ejecuciones posteriores para no destruir
anotaciones. Si el banco cambia, hay que actualizarla usando el nuevo manifiesto
y revisar de nuevo hashes/fuentes. `--output-dir` permite otra carpeta **fuera**
del banco; dentro del repositorio solo permite la carpeta ignorada `data/`.
No se envían archivos a servicios externos.

Validación aislada:

```sh
python3 -m unittest discover -s research/local_bank -p 'test_*.py' -v
```
