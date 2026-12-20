# The Groove — OFFGRID Audio · 0.8.0 Isolation Beta
Edición de timing de loops para House, Tech House y Minimal Deep Tech, con reconocimiento y separación de percusión real.

## Motores
- Groove Engine: detección adaptativa de ataques, swing, humanize, modo Free, bloqueo y transferencia de microtiming desde referencia local. House 2026 y Tech House Groove siguen siendo plantillas originales de diseño; no son plantillas aprendidas automáticamente de masters comerciales. Mantiene la duración y frecuencia de muestreo. Audio de salida PCM 24 bits.
- Drum Recognition Engine: 15 clases de referencia (kick, clap, snare, tom, crash, rimshot, clave, cowbell, open/closed/generic hat, shaker, conga, bongo y timbale). Clasificador jerárquico más un especialista entrenado con procesamiento de kicks reales. Etiquetado conservador, no garantizado al 95%. Subtipos de hat ambiguos se retienen como hi-hat genérico. Clave, cowbell y rimshot tienen pocos orígenes y no disponen de una validación independiente.
- Drum Separation Engine: máscara espectral contextual de 64 bandas, entrenamiento supervisado con mezclas de WAV reales reservando fuentes/patrones. Mantiene energía no asignada en el residual. Cada stem estimado tiene su propia detección, marcador y timing. La edición consiste en sumar la diferencia entre el stem editado y el original estimado; no mueve los demás stems ni el residual. El sangrado de separación puede afectar otros instrumentos: no equivale a disponer de las pistas originales. Sin evidencia suficiente no se elimina ni mueve ese instrumento. Motor dedicado de repetición/coherencia kick/clap como fallback, nunca doble sustracción. La máscara beta opera a 32–64 kHz; fuera de este rango, solo edición global y extracción dedicada.

## Controles
Carga WAV/AIFF/FLAC/MP3 hasta 30 s; análisis en segundo plano. Verifica BPM original; sugerencia basada en nombre/duración, no estimador de tempo automático. Zoom 1x–32x, pan y FIT. PREVIEW / ORIGINAL para comparar. **ISOLATED EDIT (BETA)** se activa si hay stems soportados. APPLY TO selecciona el instrumento y sus parámetros guardados independientemente; All cambia el valor por defecto de los stems sin personalizar. Cambiar la selección no borra el groove anterior. RESET restaura todos los parámetros y categorías. En Free arrastra un marcador de su lane, doble clic para bloquear y shift-click para añadir. La corrección de etiquetas manual está disponible en modo global; no se cambia artificialmente un stem aislado de instrumento sin separarlo de nuevo. Remove resta solo el stem estimado cuando existe. Desactivar aislamiento permite groove del loop completo, no desplazamiento selectivo de una región con otras fuentes. Los instrumentos no soportados permanecen en el original. EXPORT WAV / DRAG TO DAW.

## Corpus privado y metodología
913 WAV de seis ZIP autorizados, 867 archivos únicos por huella del PCM decodificado; 46 duplicados, 203 one-shots candidatos y 664 loops candidatos. 796 archivos etiquetados con suficiente evidencia de carpeta y 6857 ventanas reales extraídas; 71 ambiguos/mixtos inventariados, no usados como eventos de una clase. Se incluyen bancos etiquetados TR-808/TR-909, y los dos nuevos bancos de bongos/congas. No se distribuye ningún WAV ni el banco de ventanas. Solo parámetros numéricos de los modelos.
Variaciones de tono, EQ, filtros, saturación, ganancia, envolvente, reflexiones, desplazamientos y combinaciones de las grabaciones. No se usaron instrumentos sintéticos ni en entrenamiento ni en las pruebas acústicas de 0.8.
La primera evaluación reservó una colección completa de bongos; para el modelo ampliado se añadió parte de la colección, reservando grupos de patrones completos identificados por nombre a varios BPM. Fuentes anteriores se agrupan por prefijos de pack. En las cajas de ritmo hay holdout de archivos/grupos de correlación dentro de una colección compartida, no un banco independiente externo. Se reutilizaron benchmarks para comparar diseños; resultados exploratorios, no certificación independiente. Ver `training/real_metrics_08.json`.
La prueba de edición aislada de mezclas de tres fuentes reales no acredita separación perfecta; residual y bleed siguen siendo posibles. Las pruebas 0.8 incluyen WAV de prueba reservados y sus versiones filtradas/ procesadas, comparación del resultado contra las fuentes reales originales, y comprobación estructural de timing/estado de groves coincidentes. En GitHub CI se ejecuta únicamente la prueba estructural y la validación del host; el material privado no se sube.

### Reproducción del entrenamiento
```bash
python -m pip install numpy scipy scikit-learn
python training/prepare_real08.py /ruta/SAMPLES.zip "/ruta/THE GROOVE — DATASET 02.zip" "/ruta/808 SAMPLES.zip" "/ruta/909 SAMPLES.zip" "/ruta/BONGOS AND CONGAS DATA 2.zip" "/ruta/BONGOS SAMPLES DATA 2.zip"
python training/extend_bongo08.py
GROOVE08_BASELINE=1 OPENBLAS_NUM_THREADS=3 python training/train_recognition08.py
OPENBLAS_NUM_THREADS=3 python training/train_recognition08.py
OPENBLAS_NUM_THREADS=3 python training/train_masks08.py
python training/assemble_models08.py
```
El material privado derivado se excluye por gitignore. Para el benchmark inicial cross-bank, entrenar antes de ejecutar extend_bongo08.py. Los materiales y modelos de versiones antiguas no se enlazan, y las pruebas históricas de instrumentos generados no se ejecutan en 0.8.

## Build
```bash
cmake -S . -B engine-build -DGROOVE_ENGINE_ONLY=ON
cmake --build engine-build
ctest --test-dir engine-build --output-on-failure
```
Workflow de macOS Apple Silicon construye VST3 y Audio Unit con JUCE, valida estructura, arquitectura, instalación y carga nativa. Firma ad hoc, sin notarización Apple. No se requiere CMake para instalar. FL Studio, escucha/arras­tre en hardware real y aceptación de Gatekeeper deben verificarse con el usuario.
