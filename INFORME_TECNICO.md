# Informe técnico: Detector Forense de Deepfakes de Voz

Informe de auditoría del repositorio. La fuente de verdad para los conteos es `data/metadata.csv`; para la evaluación, los CSV de `evaluation/results/`. La actualización siguiente registra el estado posterior a la incorporación de XTTS-v2 y al reentrenamiento; algunas tablas detalladas más abajo conservan la auditoría anterior y se identifican como tales.

## Actualización XTTS-v2 y modelos (15-12-2026)

- `data/metadata.csv` conserva 2.022 filas y el balance 1.011 reales / 1.011 fakes, sin fuga de `speaker_id` entre splits.
- `data/add_xtts_samples.py` sustituyó 160 fakes limpios de train, 32 de val y 32 de test por clones locales XTTS-v2. Las 32 muestras seleccionadas de test tienen sus copias `whatsapp`, `phone` y `noise` regeneradas y etiquetadas con `tts_engine=xtts_v2`.
- Los WAV nuevos son mono, PCM_16, 16 kHz, 64.000 muestras y pico 0,95. La distribución limpia XTTS es 160/32/32; contando degradaciones, `xtts_v2` suma 320 filas en el manifiesto.
- Se reentrenaron `models/cnn_spectral/baseline_mfcc.joblib`, `models/cnn_spectral/best_cnn.pt` y `models/wav2vec/best_w2v.pt`. CNN y Wav2Vec2 entrenaron en CUDA; el Random Forest de scikit-learn se ejecuta en CPU.
- La evaluación actual (`predictions.csv`, `metrics_by_scenario.csv` y `metrics_engine_condition.csv`) cubre 1.064 audios y contiene las tres predicciones sin valores ausentes.

Resultados actuales para «Limpio · XTTS» (133 reales y 32 fakes; umbral 0,5):

| Modelo | ROC-AUC | EER | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Baseline RF | 0,851 | 0,180 | 0,525 | 0,824 |
| CNN 2D | 1,000 | 0,000 | 1,000 | 1,000 |
| Wav2Vec2 | 0,994 | 0,015 | 0,928 | 0,970 |

El subconjunto XTTS de test es reducido y no balanceado (133 reales frente a 32 fakes); interpretar F1 y accuracy teniendo en cuenta esa composición. Los CSV de evaluación son la fuente de verdad para las métricas completas.

## 1. Dataset y Preprocesamiento (`data/`)

### Manifiesto y tamaño real

`data/metadata.csv` contiene **2.022 filas**, 2.022 rutas únicas y ninguna ruta inexistente. Los 2.022 WAV referenciados se verificaron como PCM de 16 bits, mono, 16 kHz y 4,0 s (64.000 muestras). La distribución está balanceada: **1.011 reales** (`label=0`) y **1.011 sintéticos** (`label=1`).

El orden de columnas que tiene el archivo actual es `file_path,label,speaker_id,tts_engine,condition,split`. Esto difiere del orden que el README declara como contrato (`...,split,condition`); el código de carga accede por nombre de columna, pero conviene mantener una única especificación para futuras exportaciones.

| Split | Total | Real (0) | Fake (1) | Clean | WhatsApp | Phone | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 786 | 393 | 393 | 786 | 0 | 0 | 0 |
| val | 172 | 86 | 86 | 172 | 0 | 0 | 0 |
| test | 1.064 | 532 | 532 | 266 | 266 | 266 | 266 |
| **Total** | **2.022** | **1.011** | **1.011** | **1.224** | **266** | **266** | **266** |

Conteo exacto por `tts_engine` (todos los registros `none` son reales; todos los demás son sintéticos):

| `tts_engine` | Total | `label=0` | `label=1` |
|---|---:|---:|---:|
| `none` | 1.011 | 1.011 | 0 |
| `edge_tts` | 244 | 0 | 244 |
| `edge_tts_ar` | 80 | 0 | 80 |
| `edge_tts_us` | 80 | 0 | 80 |
| `edge_tts_cl` | 58 | 0 | 58 |
| `edge_tts_co` | 54 | 0 | 54 |
| `edge_tts_es` | 59 | 0 | 59 |
| `edge_tts_mx` | 63 | 0 | 63 |
| `edge_tts_pe` | 53 | 0 | 53 |
| `xtts_v2` | 320 | 0 | 320 |
| **Total** | **2.022** | **1.011** | **1.011** |

Distribución de motores por partición:

| Split | `none` | `edge_tts` | `edge_tts_ar` | `edge_tts_us` | `edge_tts_cl` | `edge_tts_co` | `edge_tts_es` | `edge_tts_mx` | `edge_tts_pe` | `xtts_v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 393 | 0 | 0 | 0 | 42 | 45 | 51 | 54 | 41 | 160 |
| val | 86 | 0 | 0 | 0 | 16 | 9 | 8 | 9 | 12 | 32 |
| test | 532 | 244 | 80 | 80 | 0 | 0 | 0 | 0 | 0 | 128 |

Distribución por condición y clase:

| Condición | Split(s) | Real (0) | Fake (1) | Total |
|---|---|---:|---:|---:|
| `clean` | train, val y test | 612 | 612 | 1.224 |
| `whatsapp` | test | 133 | 133 | 266 |
| `phone` | test | 133 | 133 | 266 |
| `noise` | test | 133 | 133 | 266 |

Las tres degradaciones se generan solo desde las 266 muestras limpias de test (133 reales y 133 sintéticas), y se conserva la clase y el `speaker_id` de la fuente. Por eso las particiones de entrenamiento y validación solo contienen `clean`; el test suma 266 limpias y 798 versiones degradadas.

### Fuentes, normalización y degradaciones

- `data/build_full_dataset.py` toma voz real del subconjunto español de MLS (`facebook/multilingual_librispeech`, streaming); filtra audios de al menos 3 s y limita la recolección a 40 clips por locutor. La normalización común convierte a mono promediando canales, remuestrea a 16 kHz, recorta silencios con `librosa.effects.trim(top_db=25)`, trunca o rellena con ceros hasta 4 s y escala el pico absoluto a `0.95`. Se escriben WAV PCM_16.
- La generación XTTS original de ese script usa XTTS-v2, español, temperatura `0.7`, sin división de texto y condicionamiento por voz. El script también genera Cross-TTS con `edge_tts` y `ffmpeg`.
- `data/fix_fake_audios.py` regenera ficheros limpios bajo `data/processed/fake_xtts/` con `edge_tts.Communicate` y actualiza `tts_engine` a `edge_tts_<región>`. Posteriormente, `data/add_xtts_samples.py` reemplazó 224 ficheros seleccionados (160 train, 32 val, 32 test) por clones Coqui XTTS-v2 generados desde el snapshot local; esos registros y sus degradaciones de test están identificados como `xtts_v2`. Los demás fakes de ese directorio siguen siendo Edge-TTS, así que el nombre de carpeta por sí solo no determina la procedencia.
- `data/create_degraded_test.py` genera:
  - `whatsapp`: codifica y decodifica Opus a 16 kb/s, 16 kHz, mono, y vuelve a normalizar longitud y pico.
  - `phone`: filtro paso alto de 300 Hz y paso bajo de 3.400 Hz, conversión a 8 kHz, remuestreo de vuelta a 16 kHz y normalización.
  - `noise`: ruido gaussiano para una relación señal/ruido de 15 dB; usa `numpy.random.default_rng(42)`.
- `data/add_team_voices.py` convierte audios propios con `ffmpeg` a mono/16 kHz, aplica el mismo trim de 25 dB, ajuste a 4 s y pico 0,95, y genera clones XTTS. Las filas del equipo quedan asignadas a test.

### Particiones y control de fuga de locutores

`assign_speaker_splits()` en `data/build_full_dataset.py` obtiene los identificadores únicos, los ordena, los baraja con semilla `42` y asigna locutores completos: primeros `int(0.70*n)` a train, hasta `int(0.85*n)` a val y el resto a test. Los clones conservan el `speaker_id` de la voz real que los condicionó. Las degradaciones heredan el split test y el locutor de su audio limpio. Las voces propias también se añaden solo a test.

Comprobación sobre el manifiesto actual: 16 locutores únicos en train, 3 en val y 11 en test; las intersecciones train/val, train/test y val/test son **cero**. No hay fuga de `speaker_id` entre particiones. La misma identidad puede aparecer como real y fake dentro de su partición —por ejemplo, voz original y clon—, lo cual es intencional; no se comparte entre train, val y test.

### Integridad y diferencias de inventario

`data/metadata.csv` es el universo experimental: tiene 2.022 rutas válidas y únicas. `data/processed/real/` contiene 1.012 WAV en disco, pero solo **612** aparecen en el manifiesto (400 no están referenciados y no cuentan como muestras del experimento). Todos los 551 WAV de `fake_xtts`, 61 de `fake_cross_tts` y los 266 de cada subcarpeta degradada sí están referenciados; 224 de esos fakes limpios se sustituyeron por XTTS-v2. `data/sample/metadata_sample.csv` es un manifiesto de desarrollo separado de 40 ejemplos y no forma parte de esos 2.022 registros.

## 2. Extracción de Características y Baseline (`features/` y `models/baseline/`)

### Características acústicas

`features/extract_features.py` fija `SAMPLE_RATE=16_000`, `CLIP_SECONDS=4`, `N_FFT=1024`, `HOP_LENGTH=512`, `N_MELS=128` y `N_MFCC=40`. `load_fixed_audio()` carga mono con librosa, remuestrea si hace falta y trunca/rellena a 64.000 muestras. No aplica trim ni normalización de amplitud: se asume que el preprocesamiento del dataset ya lo hizo.

El baseline calcula `librosa.feature.mfcc(..., n_mfcc=40, n_fft=1024, hop_length=512)` y promedia cada coeficiente a lo largo del tiempo; la entrada al clasificador es un vector de **40 valores**. No calcula deltas, delta-deltas, varianzas, cuantiles ni otras estadísticas temporales. En la ruta de características compartida, `extract_mfcc_and_logmel()` devuelve además Log-Mel, no características adicionales para el RF.

### Random Forest y estado real de `models/baseline/`

El artefacto cargado por la evaluación es `models/cnn_spectral/baseline_mfcc.joblib`; se inspeccionó y es un `sklearn.ensemble.RandomForestClassifier` serializado con scikit-learn 1.9.1. Sus parámetros efectivos son:

| Parámetro | Valor |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | `None` (sin límite explícito) |
| `criterion` | `gini` |
| `max_features` | `sqrt` |
| `bootstrap` | `True` |
| `random_state` | 42 |
| `n_jobs` | 1 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1 |

`models/baseline/` contiene solo `.gitkeep`: no hay en esa carpeta ni entrenador ni pesos. `evaluation/predictors.py` apunta `BASELINE_PATH` a `models/cnn_spectral/baseline_mfcc.joblib`; también contiene una rutina de reentrenamiento RF de compatibilidad que usa 200 árboles, semilla 42 y train. El notebook `notebooks/02_baseline_y_cnn.ipynb` es el entrenamiento disponible: calcula las características de train/val, ajusta RF y XGBoost y guarda el que tenga mayor ROC-AUC de validación. En el entorno auditado XGBoost no está instalado; el RF se pudo entrenar de forma aislada. El notebook, por tanto, no es actualmente un comando reproducible de RF-only sin esa dependencia.

El RF actual se reentrenó con las 786 filas de train (200 árboles, `random_state=42`, `n_jobs=1`); la implementación de scikit-learn no utiliza CUDA y no conserva métricas de validación en el joblib. El `predict_baseline()` calcula la media de probabilidad por árbol cuando detecta árboles de sklearn, para mantener probabilidades válidas con formatos de árbol antiguos.

## 3. CNN Espectral 2D (`models/cnn_spectral/`)

### Entrada y normalización espectral

La CNN recibe el Log-Mel de 4 s a 16 kHz: `n_fft=1024`, `hop_length=512`, `n_mels=128`. Se calcula el espectrograma de potencia, se convierte con `librosa.power_to_db(ref=np.max)` y se estandariza por ejemplo restando la media y dividiendo por la desviación estándar más `1e-6`. Con el centrado por defecto de librosa son 126 frames; la forma de un ejemplo es `(1, 128, 126)` y la de inferencia batched `(1, 1, 128, 126)`.

### Arquitectura exacta

La implementación `SpectralCNN` está en `models/cnn_spectral/infer.py` y el código de entrenamiento está en el notebook:

1. `Conv2d(1,32,3,padding=1,bias=False)` → `BatchNorm2d(32)` → ReLU → `MaxPool2d(2)`.
2. `Conv2d(32,64,3,padding=1,bias=False)` → `BatchNorm2d(64)` → ReLU → `MaxPool2d(2)`.
3. `Conv2d(64,128,3,padding=1,bias=False)` → `BatchNorm2d(128)` → ReLU → `MaxPool2d(2)`.
4. `Conv2d(128,256,3,padding=1,bias=False)` → `BatchNorm2d(256)` → ReLU → `AdaptiveAvgPool2d((1,1))`.
5. Clasificador: Flatten → Dropout `0.4` → Linear `256→64` → ReLU → Dropout `0.3` (`0.4*0.75`) → Linear `64→1` (logit).

### Entrenamiento

El notebook cachea 958 espectrogramas de desarrollo en `features/cache/logmel/` y escribe `features/cache/dev_manifest.csv`: 786 train y 172 val; test no participa. La CNN usa batch size 32, shuffle en train, BCEWithLogitsLoss, AdamW (`lr=1e-3`, `weight_decay=1e-4`), clipping de gradiente a norma 1, y `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)`. Semilla: 42. Límite: 35 épocas; early stopping tras 8 épocas sin mejora, ordenando por `(round(ROC-AUC,6), -val_loss)`. Durante train se aplica SpecAugment probabilístico: con probabilidad 0,5 se enmascara una banda Mel de ancho aleatorio 4–15; independientemente, con probabilidad 0,5 se enmascara un tramo temporal de ancho 4–15. Val no se aumenta.

`best_cnn.pt` contiene los parámetros y configuración espectral; tras el reentrenamiento en CUDA, `val_metrics` es accuracy 1,0, F1 1,0, AUC 1,0 y loss `0.002455365179420644`. El notebook no contiene un módulo de entrenamiento bajo `models/cnn_spectral/`; además, su resumen de consola conserva una línea de baseline hardcodeada de una ejecución anterior, no una lectura de los pesos o métricas actuales.

## 4. Modelo Wav2Vec2 (`models/wav2vec/`)

### Backbone, fine-tuning y cabeza

El backbone es `facebook/wav2vec2-base` de Hugging Face (`hidden_size=768`, 12 bloques Transformer), cargado con `apply_spec_augment=False` y `layerdrop=0.0`. `freeze_backbone()` congela todo primero y deja entrenables únicamente los dos últimos bloques Transformer (índices 10 y 11); el extractor convolucional y los primeros 10 bloques quedan congelados.

Antes del backbone se normaliza cada waveform con media cero y desviación estándar unitaria por clip: `(wave-mean)/(std+1e-7)`. Se promedian los estados ocultos sobre la dimensión temporal (`mean(dim=1)`, vector de 768) y se aplica `Dropout(0.3)` + `Linear(768,1)` para producir un logit; sigmoid en inferencia da la probabilidad fake. El checkpoint solo conserva los parámetros entrenables (34 tensores) en FP16; la inferencia los convierte a float32 y vuelve a cargar el backbone preentrenado.

### Hiperparámetros y artefacto actual

| Parámetro | Valor predeterminado |
|---|---|
| Batch size | 8 |
| Épocas máximas | 15 |
| Early stopping | patience 4 |
| LR de la cabeza | `1e-3` |
| LR del backbone entrenable | `3e-5` |
| Optimizador | AdamW, `weight_decay=1e-4` |
| Scheduler | ReduceLROnPlateau, factor `0.5`, patience 2 |
| Dropout | 0.3 |
| Gradiente | clipping a norma 1 |
| Semilla | 42 |
| Aumentación | desactivada por defecto (`--augment` la activa) |

Con `--augment`, se aplica ganancia uniforme entre 0,5 y 1, desplazamiento circular aleatorio de ±1.600 muestras (±0,1 s) y, con probabilidad 0,3, ruido gaussiano a SNR aleatoria de 20–40 dB. No se simulan las degradaciones exactas de test. El bucle no usa autocast ni entrenamiento mixed-precision: el entrenamiento es float32; la conversión a float16 ocurre al serializar los parámetros entrenables.

El checkpoint actual registra `epoch=6`, `n_trainable_layers=2`, 14,2 M parámetros entrenables de 94,4 M y validación accuracy/F1/AUC `1.0` (loss `0.000324517726724924`). `training_history.csv` tiene 6 épocas y `training_curves.png` grafica loss de train/val y AUC/F1 de validación. Este entrenamiento se ejecutó en CUDA con `HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1`.

## 5. Resultados Cuantitativos Completos (`evaluation/results/`)

### Lectura de las métricas

La evaluación toma `split=test` y usa umbral fijo `0.5` para accuracy, F1, precision y recall. AUC mide ordenamiento de scores, no calibración de ese umbral. EER es la tasa donde FPR y FNR quedan más próximas en la curva ROC; el CSV también conserva `eer_threshold`. `metrics_by_scenario.csv` tiene 21 filas (7 escenarios × 3 modelos). `metrics_engine_condition.csv` tiene 48 filas; para cada motor y condición compara los reales de esa condición con los fakes de ese motor. El CSV por motor solo define `auc`, `eer`, `f1` y `n`; no contiene accuracy, precision o recall. El CSV por escenario sí conserva todos esos campos.

**Cobertura XTTS actual:** «Limpio · XTTS» contiene 165 audios (133 reales y 32 XTTS), por lo que ya hay métricas válidas. AUC/EER/F1/accuracy son 0,851/0,180/0,525/0,824 para el baseline; 1,000/0,000/1,000/1,000 para CNN; y 0,994/0,015/0,928/0,970 para Wav2Vec2. `ENGINE_LABELS` solo conoce `xtts_v2` y `edge_tts`, así que la figura de motor/condición omite las variantes `edge_tts_us` y `edge_tts_ar` presentes en el CSV.

Los bloques CSV siguientes conservan la captura de la evaluación anterior a la incorporación de XTTS-v2; no son las métricas vigentes. Los artefactos actuales en `evaluation/results/` son la fuente de verdad.

### `evaluation/results/metrics_by_scenario.csv` — captura anterior

```csv
scenario,model,model_name,n,n_real,n_fake,accuracy,f1,precision,recall,auc,eer,eer_threshold
Limpio · XTTS,baseline,Baseline RF (MFCC),133,133,0,0.9849624060150376,0.0,0.0,0.0,,,
Limpio · XTTS,cnn,CNN 2D (Log-Mel),133,133,0,1.0,0.0,0.0,0.0,,,
Limpio · XTTS,w2v,Wav2Vec2,133,133,0,0.9699248120300752,0.0,0.0,0.0,,,
Cross-TTS,baseline,Baseline RF (MFCC),194,133,61,0.6752577319587629,0.0,0.0,0.0,0.471773696536423,0.49026254159990135,0.085
Cross-TTS,cnn,CNN 2D (Log-Mel),194,133,61,0.6855670103092784,0.0,0.0,0.0,0.8667570565758659,0.2312954517441144,5.435421917354688e-05
Cross-TTS,w2v,Wav2Vec2,194,133,61,0.7938144329896907,0.5555555555555556,0.8620689655172413,0.4098360655737705,0.9209910020954024,0.11820534943917171,0.0012159576872363687
Limpio · todo,baseline,Baseline RF (MFCC),266,133,133,0.6428571428571429,0.45714285714285713,0.9523809523809523,0.3007518796992481,0.7338458929278083,0.2969924812030075,0.15
Limpio · todo,cnn,CNN 2D (Log-Mel),266,133,133,0.7406015037593985,0.649746192893401,1.0,0.48120300751879697,0.9388885748205099,0.14285714285714285,9.584469808032736e-05
Limpio · todo,w2v,Wav2Vec2,266,133,133,0.849624060150376,0.8290598290598291,0.9603960396039604,0.7293233082706767,0.9629713381197355,0.08270676691729326,0.001992884324863553
WhatsApp Opus,baseline,Baseline RF (MFCC),266,133,133,0.6203007518796992,0.39520958083832336,0.9705882352941176,0.24812030075187969,0.7060602634405563,0.3571428571428571,0.08
WhatsApp Opus,cnn,CNN 2D (Log-Mel),266,133,133,0.6203007518796992,0.3878787878787879,1.0,0.24060150375939848,0.9458985810390639,0.14285714285714288,7.335116242757067e-05
WhatsApp Opus,w2v,Wav2Vec2,266,133,133,0.8533834586466166,0.8326180257510729,0.97,0.7293233082706767,0.9617276273390242,0.10526315789473684,0.0016801625024527311
Llamada 8 kHz,baseline,Baseline RF (MFCC),266,133,133,0.5,0.0,0.0,0.0,0.6497540844592684,0.3533834586466166,0.15
Llamada 8 kHz,cnn,CNN 2D (Log-Mel),266,133,133,0.5225563909774437,0.08633093525179857,1.0,0.045112781954887216,0.8892532082084912,0.2406015037593985,0.00011012137838406488
Llamada 8 kHz,w2v,Wav2Vec2,266,133,133,0.6203007518796992,0.3878787878787879,1.0,0.24060150375939848,0.8975634575159704,0.1879699248120301,6.712142931064591e-05
Ruido,baseline,Baseline RF (MFCC),266,133,133,0.5488721804511278,0.21052631578947367,0.8421052631578947,0.12030075187969924,0.6676748261631523,0.4323308270676692,0.095
Ruido,cnn,CNN 2D (Log-Mel),266,133,133,0.5,0.6666666666666666,0.5,1.0,0.6361297981796596,0.36466165413533835,1.0
Ruido,w2v,Wav2Vec2,266,133,133,0.5,0.0,0.0,0.0,0.770535360958788,0.30827067669172936,0.00013211779878474772
Voces del equipo,baseline,Baseline RF (MFCC),24,12,12,0.75,0.7,0.875,0.5833333333333334,0.8680555555555555,0.08333333333333334,0.455
Voces del equipo,cnn,CNN 2D (Log-Mel),24,12,12,0.9166666666666666,0.9090909090909091,1.0,0.8333333333333334,1.0,0.0,0.07177148759365082
Voces del equipo,w2v,Wav2Vec2,24,12,12,0.875,0.8888888888888888,0.8,1.0,0.9861111111111112,0.125,0.9998582601547241
```

### `evaluation/results/metrics_engine_condition.csv` — captura anterior

```csv
tts_engine,condition,model,auc,eer,f1,n
edge_tts_us,clean,baseline,0.9815162907268171,0.0717418546365915,0.5660377358490566,169
edge_tts_us,clean,cnn,1.0,0.0,1.0,169
edge_tts_us,clean,w2v,1.0,0.0,0.9473684210526315,169
edge_tts_us,whatsapp,baseline,0.9756683375104428,0.0830200501253133,0.5769230769230769,169
edge_tts_us,whatsapp,cnn,1.0,0.0,0.5882352941176471,169
edge_tts_us,whatsapp,w2v,1.0,0.0,0.96,169
edge_tts_us,phone,baseline,0.9512322472848789,0.11079782790309103,0.0,169
edge_tts_us,phone,cnn,0.9724310776942355,0.0717418546365915,0.0,169
edge_tts_us,phone,w2v,0.9928989139515455,0.0289264828738513,0.36363636363636365,169
edge_tts_us,noise,baseline,0.9513366750208856,0.13711361737677524,0.30434782608695654,169
edge_tts_us,noise,cnn,0.6428571428571429,0.35714285714285715,0.35121951219512193,169
edge_tts_us,noise,w2v,0.9365079365079364,0.1157059314954052,0.0,169
edge_tts_ar,clean,baseline,0.9302422723475355,0.18744778613199664,0.7936507936507936,169
edge_tts_ar,clean,cnn,1.0,0.0,0.875,169
edge_tts_ar,clean,w2v,0.9970760233918129,0.007518796992481203,0.9473684210526315,169
edge_tts_ar,whatsapp,baseline,0.9404761904761905,0.18744778613199664,0.6545454545454545,169
edge_tts_ar,whatsapp,cnn,1.0,0.0,0.6415094339622641,169
edge_tts_ar,whatsapp,w2v,0.9956140350877194,0.011278195488721804,0.96,169
edge_tts_ar,phone,baseline,0.9132205513784462,0.10557644110275691,0.0,169
edge_tts_ar,phone,cnn,0.9532163742690059,0.08939014202172099,0.2857142857142857,169
edge_tts_ar,phone,w2v,1.0,0.0,0.8,169
edge_tts_ar,noise,baseline,0.7612781954887218,0.3824143692564745,0.375,169
edge_tts_ar,noise,cnn,0.6428571428571429,0.35714285714285715,0.35121951219512193,169
edge_tts_ar,noise,w2v,0.7218045112781954,0.3936925647451963,0.0,169
edge_tts,clean,baseline,0.471773696536423,0.49026254159990135,0.0,194
edge_tts,clean,cnn,0.8667570565758659,0.2312954517441144,0.0,194
edge_tts,clean,w2v,0.9209910020954024,0.11820534943917171,0.5555555555555556,194
edge_tts,whatsapp,baseline,0.40860347590287194,0.5531246148157278,0.0,194
edge_tts,whatsapp,cnn,0.882041168495008,0.1759521755207691,0.0,194
edge_tts,whatsapp,w2v,0.9191421175890546,0.14519906323185014,0.5617977528089888,194
edge_tts,phone,baseline,0.3163441390361149,0.6504991988167139,0.0,194
edge_tts,phone,cnn,0.8024158757549611,0.258967089855787,0.0,194
edge_tts,phone,w2v,0.7808455565142365,0.2746826081597436,0.0,194
edge_tts,noise,baseline,0.44502650067792426,0.5292123752002958,0.0,194
edge_tts,noise,cnn,0.62818932577345,0.373536299765808,0.47843137254901963,194
edge_tts,noise,w2v,0.7013435227412794,0.36077899667200786,0.0,194
```

### Interpretación y figuras

En el test limpio XTTS, la CNN obtiene AUC/F1 de 1,000/1,000, Wav2Vec2 0,994/0,928 y el baseline 0,851/0,525. En el conjunto limpio total (n=266), AUC/F1 son 0,760/0,589 para baseline, 0,699/0,663 para CNN y 0,945/0,762 para Wav2Vec2. El AUC no sustituye F1 al umbral 0,5 y el subconjunto XTTS de test es pequeño y desbalanceado (133 reales, 32 fakes).

Las nueve figuras actuales de `evaluation/results/figures/` significan:

| Archivo | Qué representa |
|---|---|
| `roc_por_escenario.png` | Curvas ROC de los tres modelos en escenarios con ambas clases; anota AUC/EER y `n`. Incluye «Limpio · XTTS». |
| `roc_baseline.png` | Curvas ROC del baseline RF comparadas entre escenarios válidos. |
| `roc_cnn.png` | Curvas ROC de la CNN comparadas entre escenarios válidos. |
| `roc_w2v.png` | Curvas ROC de Wav2Vec2 comparadas entre escenarios válidos. |
| `eer_comparativa.png` | Barras de EER por escenario y modelo; menor es mejor. |
| `f1_comparativa.png` | Barras de F1 por escenario al umbral fijo 0,5. |
| `eer_heatmap.png` | Mapa de calor de EER (%) por modelo y escenario válido. |
| `matrices_confusion.png` | Matrices 2×2 por modelo/escenario, con conteos y porcentajes normalizados por clase real, umbral 0,5. |
| `auc_motor_condicion.png` | Mapa de calor de AUC por motor y condición. El código de etiquetas actual solo dibuja motores presentes en `ENGINE_LABELS` (`xtts_v2`, `edge_tts`); omite las variantes `edge_tts_us` y `edge_tts_ar` que sí están en el CSV. |

## 6. Aplicación Web (`app/app.py`)

### Flujo de inferencia

La interfaz Gradio acepta upload o micrófono (`gr.Audio(type="filepath")`). `prepare_windows()` carga en mono a 16 kHz, mide la duración antes del trim, recorta silencios a `top_db=25` y normaliza el pico absoluto a 0,95. Rechaza silencio/vacío. Define clips de 64.000 muestras, crea como máximo tres ventanas no solapadas, rellena con ceros la última y escribe PCM_16 temporal a 16 kHz. El número se calcula con división entera `len(y)//CLIP`, con mínimo 1 y máximo 3: audios largos quedan limitados a 12 s; los segmentos sobrantes que no completan otra ventana se descartan.

Cada predictor procesa cada ventana y la app promedia sus probabilidades por modelo. La CNN recibe la primera ventana para mostrar el espectrograma Log-Mel (128 bandas); el resultado visual muestra la probabilidad fake y aplica umbral 0,5 para etiquetar REAL/FAKE. Si los modelos profundos discrepan, muestra «resultado no concluyente»; el baseline sigue apareciendo como resultado individual. Solo se exponen predictores cuyos pesos están disponibles. Si no hay ninguno, analizar produce un error explícito.

Las funciones `predict_baseline`, `predict_cnn` y `predict_w2v` devuelven un `float` de probabilidad fake `[0,1]`: respectivamente RF sobre los 40 MFCC medios, CNN sobre Log-Mel y Wav2Vec2 sobre waveform normalizada. `results_html()` muestra también la duración original, número de ventanas y umbral. Las ventanas temporales se guardan en un directorio `deepfake_demo_` del sistema temporal.

### Ejemplos configurados

Si existe `data/sample/demo/`, `examples()` carga todos sus WAV ordenados por nombre:

| Ruta | Etiqueta UI | Procedencia actual |
|---|---|---|
| `data/sample/demo/1_voz_real_equipo.wav` | Voz real de referencia | Copia exacta de `data/processed/real/real_spk10206_0160.wav`. |
| `data/sample/demo/2_clon_xtts_equipo.wav` | Clon XTTS de esa voz | Copia actualizada de `data/processed/fake_xtts/fake_xtts_spk_10206_0479.wav`, generada con XTTS-v2 y condicionada con la voz real `spk_10206`. |
| `data/sample/demo/3_clon_xtts_whatsapp.wav` | El clon tras pasar por WhatsApp | Copia actualizada de `data/processed/test_degraded/whatsapp/fake_xtts_spk_10206_0479_whatsapp.wav`, regenerada desde el clon XTTS-v2. |
| `data/sample/demo/4_fake_edge_tts.wav` | Fake de edge-tts (motor no visto) | Copia exacta de `data/processed/fake_cross_tts/fake_cross_0000.wav`. |

Los cuatro WAV de demo son de 16 kHz, mono y 4 s. Si la carpeta `demo` no contiene WAV, el fallback carga los dos primeros ficheros ordenados de `data/sample/real/` y los dos primeros de `data/sample/fake/`; son ejemplos de desarrollo y no parte del manifiesto completo. La app se inicia desde la raíz con `python -m app.app` y, por defecto, sirve en `http://127.0.0.1:7860`.
