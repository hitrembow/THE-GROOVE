# The Groove — OFFGRID Audio · 0.6 engine beta
Edición de timing de loops para House, Tech House y Minimal Deep Tech.

## Motores
- Groove Engine: detección espectral adaptativa, grid 1/8 o 1/16, swing, humanize, edición Free, bloqueo de ataques, extracción de microtiming desde referencia local. House 2026 y Tech House Groove son ahora plantillas originales de diseño, no aprendidas de tracks comerciales. A 128 BPM, 58% de swing retrasa la segunda semicorchea 18.75 ms al 100% de intensidad. Exportación a PCM 24 bits, duración y frecuencia de muestreo originales.
- Drum Recognition Engine: MLP compacto multilabel, 8 clases (kick, hi-hat, shaker, conga, bongo, timbale, clap/snare y other). Etiqueta principal conservadora, fallback a familias, corrección manual. No es un transcriptor perfecto de mezclas: cada marcador sigue correspondiendo a una región de audio.
- Drum Separation Engine: por defecto, extracción dedicada de kick/clap repetitivos mediante coincidencia temporal y coherencia de forma de onda. En otras percusiones Remove hace edición de regiones, no separación de fuentes. SMART REMOVE (BETA), desactivado por defecto, usa máscaras espectrales estéreo enlazadas; puede alterar otros sonidos o dejar restos. No habilita movimiento independiente de fuentes simultáneas. Modo experimental no disponible por encima de 96 kHz. El registro Other/Unclassified no tiene un stem independiente editable.

## Uso
Carga WAV/AIFF/FLAC/MP3, hasta 30 s. La barra de información muestra las etapas reales de análisis en segundo plano. Verifica BPM original; sugerencia basada en nombre/duración, no estimador automático de audio. Zoom 1x–32x, barra de desplazamiento y FIT; ambas formas de onda y las pistas usan la misma rejilla. PREVIEW / ORIGINAL para comparar. Right-click en un marcador para corregir su instrumento; doble clic para bloquear y shift-click para añadir. Free permite arrastrar marcas. Lock Kick, Remove Kick y Remove Clap son controles independientes. RESTORE ALL restaura las categorías. RESET anula el groove. CLEAR LOOP descarga la muestra. Exporta o arrastra el WAV final hacia el DAW. Si el host no acepta drag nativo, exporta a Finder.

## Corpus y reproducibilidad
Esta versión no utiliza el clasificador anterior. Todos los pesos de OffgridModel.h proceden exclusivamente de 2.048 sonidos originales sintetizados por training/train_offgrid.py. No se incluyen grabaciones comerciales, pesos externos ni se entrenó con la colección aportada anteriormente.
```bash
python -m pip install numpy scipy
OPENBLAS_NUM_THREADS=3 python training/train_offgrid.py
```
Genera 48.000 ejemplos de entrenamiento, 6.000 de validación y 6.000 de prueba; separación por sonido fuente antes de elaborar mezclas. training/output/metrics.json documenta resultados exclusivamente sintéticos, no validez en grabaciones reales. La separación por máscara tiene un rendimiento inicial modesto (especialmente clap). No se promete eliminación transparente. El entrenamiento es un prototipo, no prueba de producto comercial. Antes de entrenar con fuentes externas, verificar permiso explícito para entrenamiento ML y distribución de pesos.

## Build y verificación
```bash
cmake -S . -B engine-build -DGROOVE_ENGINE_ONLY=ON
cmake --build engine-build
ctest --test-dir engine-build --output-on-failure
```
Para Mac Apple Silicon, el workflow de GitHub genera VST3 y AU con JUCE, prueba DSP, verifica arquitectura y firma ad hoc (no notarización). Instala copiando los bundles a las carpetas estándar de plugins; escanea en FL Studio. No se requiere CMake para cargar los bundles compilados. Requiere pruebas en hardware y FL Studio, incluidas compatibilidad de drag, UI y escucha de loops reales autorizados.
