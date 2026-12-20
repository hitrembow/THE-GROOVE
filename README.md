# The Groove — OFFGRID Audio · 0.7 real-data engine beta
Edición de timing de loops para House, Tech House y Minimal Deep Tech.

## Motores
- Groove Engine: detección espectral adaptativa, grid 1/8 o 1/16, swing, humanize, edición Free, bloqueo de ataques, extracción de microtiming desde referencia local. House 2026 y Tech House Groove son ahora plantillas originales de diseño, no aprendidas de tracks comerciales. A 128 BPM, 58% de swing retrasa la segunda semicorchea 18.75 ms al 100% de intensidad. Exportación a PCM 24 bits, duración y frecuencia de muestreo originales.
- Drum Recognition Engine: Modelo jerárquico entrenado con percusión real autorizada: familias hat, shaker, clap, snare, conga, bongo y timbale; subtipo open/closed hat con veto acústico y fallback a hi-hat no especificado. Kick permanece en el motor dedicado. Etiqueta principal conservadora, fallback a familias, corrección manual. No es un transcriptor perfecto de mezclas: cada marcador sigue correspondiendo a una región de audio.
- Drum Separation Engine: por defecto, extracción dedicada de kick/clap repetitivos mediante coincidencia temporal y coherencia de forma de onda. En otras percusiones Remove hace edición de regiones, no separación de fuentes. SMART REMOVE (BETA), desactivado por defecto, usa máscaras espectrales entrenadas con mezclas de las mismas grabaciones reales y estéreo enlazado; puede alterar otros sonidos o dejar restos. No habilita movimiento independiente de fuentes simultáneas. Modo experimental no disponible por encima de 96 kHz. El registro Other/Unclassified no tiene un stem independiente editable.

## Uso
Carga WAV/AIFF/FLAC/MP3, hasta 30 s. La barra de información muestra las etapas reales de análisis en segundo plano. Verifica BPM original; sugerencia basada en nombre/duración, no estimador automático de audio. Zoom 1x–32x, barra de desplazamiento y FIT; ambas formas de onda y las pistas usan la misma rejilla. PREVIEW / ORIGINAL para comparar. Right-click en un marcador para corregir su instrumento; doble clic para bloquear y shift-click para añadir. Free permite arrastrar marcas. Lock Kick, Remove Kick y Remove Clap son controles independientes. RESTORE ALL restaura las categorías. RESET anula el groove. CLEAR LOOP descarga la muestra. Exporta o arrastra el WAV final hacia el DAW. Si el host no acepta drag nativo, exporta a Finder.

## Corpus y reproducibilidad
Los dos ZIP privados autorizados contienen 300 WAV, 256 únicos tras deduplicación exacta. 185 archivos con etiquetas suficientemente claras aportaron 2.361 ventanas de eventos. Los demás son mixtos o ambiguos y no se usan como etiquetas independientes. Las grabaciones originales y el banco de entrenamiento no se distribuyen: solo pesos numéricos. Se incluye la metodología y métricas agregadas en `training/real_metrics_07.json`.
El reconocimiento usa variaciones de pitch (+/-3.2 semitonos), EQ, saturación, amortiguación, reflexiones, ganancia, jitter y mezclas de grabaciones. No se usaron sonidos generados por osciladores/ruido para entrenar los modelos de esta versión.
```bash
python -m pip install numpy scipy scikit-learn
GROOVE_EXTRACT_ONLY=1 OPENBLAS_NUM_THREADS=2 python training/train_real.py "/ruta/SAMPLES.zip" "/ruta/DATASET.zip"
OPENBLAS_NUM_THREADS=3 python training/train_hierarchy.py
OPENBLAS_NUM_THREADS=3 python training/train_masks_real.py
```
Separación por grupo de origen inferido antes de aumentar datos. Los grupos se reservan para validación/prueba; el conjunto de prueba se reutilizó para comparar diseños, por lo que son resultados exploratorios, no una prueba independiente definitiva. 74.5% top-1 de familia en 494 ventanas reales reservadas y 78.4% por archivo (37). La familia clap rindió bien; snare presentó baja sensibilidad. No se ha resuelto fiable y universalmente la distinción open/closed hats y el motor se abstiene cuando la cola o la clasificación no ofrecen evidencia suficiente. El modelo de separación es experimental; la prueba en mezclas derivadas de archivos reales no sustituye pruebas de escucha ni demuestra transparencia en loops completos. No se entrenó un modelo de kick por falta de one-shots de kick aislados. No se ha validado una referencia 808 completa.
El código `training/train_offgrid.py` y los pesos de la beta 0.6 permanecen solamente como historial; no se incluyen en el motor compilado de 0.7.

## Build y verificación
```bash
cmake -S . -B engine-build -DGROOVE_ENGINE_ONLY=ON
cmake --build engine-build
ctest --test-dir engine-build --output-on-failure
```
Para Mac Apple Silicon, el workflow de GitHub genera VST3 y AU con JUCE, prueba DSP, verifica arquitectura y firma ad hoc (no notarización). Instala copiando los bundles a las carpetas estándar de plugins; escanea en FL Studio. No se requiere CMake para cargar los bundles compilados. Requiere pruebas en hardware y FL Studio, incluidas compatibilidad de drag, UI y escucha de loops reales autorizados.
