# Detector Forense de Deepfakes de Voz

Proyecto de aprendizaje automático para detectar audio de voz sintético o manipulado y evaluar la robustez de los detectores frente a cambios de motor TTS y degradaciones habituales de canal. El objetivo es comparar modelos reproducibles usando un manifiesto común y datos de audio normalizados.

## Datos y formato

El manifiesto estándar del conjunto completo es `data/metadata.csv`. Debe incluir estas columnas, en este orden:

```csv
file_path,label,speaker_id,tts_engine,split,condition
```

- `file_path`: ruta relativa al archivo de audio.
- `label`: `0` para voz real y `1` para voz sintética.
- `speaker_id`: identificador seudónimo del hablante; debe permitir separar hablantes entre particiones.
- `tts_engine`: motor generador del audio sintético o `none` para voz real.
- `split`: partición del experimento, normalmente `train`, `val` o `test`.
- `condition`: condición de audio, por ejemplo `clean`, `whatsapp_opus`, `phone_8khz` o `noise_10db`.

Todos los audios WAV deben estar en mono, a 16 kHz y tener exactamente 4,0 segundos (64 000 muestras). Las particiones se deben asignar evitando que un mismo hablante aparezca en más de una partición. Los audios de muestra pueden almacenarse en `data/sample/`; los datos procesados y los pesos de modelos no se versionan.

## Estructura del repositorio

```text
data/
  sample/
    real/
    fake/
  processed/
    real/
    fake_xtts/
    fake_cross_tts/
    degraded/
      whatsapp_opus/
      phone_8khz/
      noise_10db/
features/
models/
  baseline/
  cnn_spectral/
  wav2vec/
evaluation/
  results/
app/
notebooks/
build_sample_dataset.py
requirements.txt
```

`data/sample/` contiene ejemplos pequeños para desarrollo; `data/processed/` organiza las clases y condiciones experimentales. `features/` almacena código o artefactos de extracción de características, `models/` separa las familias de modelos, `evaluation/` contiene evaluación y resultados, `app/` aloja la interfaz de demostración y `notebooks/` los análisis exploratorios.

## Reparto de módulos del equipo

- **Datos y preparación:** mantener el manifiesto, generar o validar muestras, normalizar audio y preparar las variantes de `data/processed/`.
- **Características y baseline:** implementar extracción de características acústicas en `features/` y modelos clásicos en `models/baseline/`.
- **Modelos de voz:** desarrollar y comparar la CNN espectral en `models/cnn_spectral/` y el enfoque basado en wav2vec en `models/wav2vec/`.
- **Evaluación:** diseñar particiones sin fuga de hablantes, medir resultados por motor y condición, y guardar informes en `evaluation/results/`.
- **Aplicación e integración:** exponer inferencia y resultados mediante `app/`, integrar los módulos y mantener los experimentos reproducibles.

## Instalación

Instala las dependencias base con:

```bash
pip install -r requirements.txt
```

La generación de algunas muestras puede requerir herramientas externas como `ffmpeg` y acceso a los conjuntos de datos o servicios TTS correspondientes.

## Wav2Vec2, evaluación forense y demo

Todos los comandos se ejecutan desde la raíz del repositorio, con `data/processed/` ya descomprimido.

### 1. Entrenar el modelo Wav2Vec2 (`models/wav2vec/`)

```bash
python -m models.wav2vec.train
```

- Backbone `facebook/wav2vec2-base` (la primera vez se descargan unos 360 MB de Hugging Face).
- Se congelan el extractor convolucional y las primeras 10 capas Transformer; se ajustan las 2 últimas y una cabeza `Dropout + Linear` sobre el *mean pooling* temporal de la forma de onda cruda.
- Early stopping con el mismo criterio que la CNN (ROC-AUC y, en empate, val loss). Solo usa `train` y `val`.
- Guarda `best_w2v.pt` (solo las capas entrenadas y la cabeza, en float16, unos 30 MB, por lo que cabe en GitHub), `training_history.csv` y `training_curves.png`.
- Opciones útiles: `--trainable-layers 4`, `--epochs 20`, `--batch-size 4` (si falta memoria), `--augment` (ganancia, desplazamiento y ruido suave) o `--backbone facebook/wav2vec2-xls-r-300m`.
- Prueba rápida sin el dataset completo: `python -m models.wav2vec.train --metadata data/sample/metadata_sample.csv --epochs 2`.

Inferencia, con la misma firma que la CNN:

```python
from models.wav2vec.infer import predict_w2v
predict_w2v("ruta/audio.wav")  # -> float en [0, 1], probabilidad de fake
```

### 2. Evaluación forense (`evaluation/`)

```bash
python -m evaluation.evaluate_all
```

Evalúa Baseline RF, CNN 2D y Wav2Vec2 sobre `split == test` en siete escenarios: limpio XTTS, Cross-TTS (edge-tts), limpio total, WhatsApp Opus, llamada 8 kHz, ruido y voces del equipo. Las predicciones se guardan en caché en `evaluation/results/predictions.csv`, de modo que si se reentrena un solo modelo basta con borrar su columna o usar `--recompute`. Genera:

- `metrics_by_scenario.csv` y `.md`: AUC, EER, F1, accuracy, precisión y recall.
- `metrics_engine_condition.csv`: desglose por motor TTS y condición de canal.
- `figures/`: `auc_motor_condicion.png`, `roc_por_escenario.png`, `roc_<modelo>.png`, `eer_comparativa.png`, `f1_comparativa.png`, `eer_heatmap.png` y `matrices_confusion.png`.

Con `--plots-only` se rehacen las tablas y las gráficas a partir de `predictions.csv`, sin necesidad de los audios ni de los modelos.

`evaluation/predictors.py` reúne los tres modelos con la firma `f(wav_path) -> float` y omite cualquiera cuyos pesos no estén disponibles. Si el `baseline_mfcc.joblib` original (guardado con scikit-learn 1.3.2) no se puede abrir con la versión instalada, reentrena el mismo Random Forest (200 árboles, `random_state=42`, split train) y lo guarda como `baseline_mfcc_sklearn<versión>.joblib`.

#### Resultados en test

ROC-AUC por motor TTS registrado y condición de canal (`evaluation/results/metrics_engine_condition.csv`; `n` es el número de audios del grupo):

| Motor TTS | Condición | n | Baseline RF | CNN 2D | Wav2Vec2 |
|---|---|---:|---:|---:|---:|
| `edge_tts_us` | Limpio | 169 | 0.982 | 1.000 | 1.000 |
| `edge_tts_us` | WhatsApp Opus | 169 | 0.976 | 1.000 | 1.000 |
| `edge_tts_us` | Llamada 8 kHz | 169 | 0.951 | 0.972 | 0.993 |
| `edge_tts_us` | Ruido | 169 | 0.951 | 0.643 | 0.937 |
| `edge_tts_ar` | Limpio | 169 | 0.930 | 1.000 | 0.997 |
| `edge_tts_ar` | WhatsApp Opus | 169 | 0.940 | 1.000 | 0.996 |
| `edge_tts_ar` | Llamada 8 kHz | 169 | 0.913 | 0.953 | 1.000 |
| `edge_tts_ar` | Ruido | 169 | 0.761 | 0.643 | 0.722 |
| `edge_tts` (Cross-TTS) | Limpio | 194 | 0.472 | 0.867 | 0.921 |
| `edge_tts` (Cross-TTS) | WhatsApp Opus | 194 | 0.409 | 0.882 | 0.919 |
| `edge_tts` (Cross-TTS) | Llamada 8 kHz | 194 | 0.316 | 0.802 | 0.781 |
| `edge_tts` (Cross-TTS) | Ruido | 194 | 0.445 | 0.628 | 0.701 |

Conclusiones de `evaluation/results/metrics_by_scenario.csv` (umbral de clasificación 0,5):

- En el conjunto limpio completo (n = 266), Wav2Vec2 obtiene el mejor resultado (AUC 0.963, F1 0.829), seguido de la CNN (0.939, 0.650) y el baseline (0.734, 0.457).
- En WhatsApp, Wav2Vec2 mantiene AUC 0.962 y F1 0.833. La CNN alcanza AUC 0.946, pero su F1 es 0.388; un buen AUC no garantiza una clasificación bien calibrada al umbral fijo.
- En llamada telefónica, Wav2Vec2 logra AUC 0.898 y F1 0.388; la CNN obtiene 0.889 y 0.086, y el baseline 0.650 y 0.000.
- Con ruido, Wav2Vec2 tiene el AUC más alto (0.771) pero F1 0.000; la CNN alcanza F1 0.667 con AUC 0.636. Esto muestra que el umbral 0,5 produce decisiones muy distintas de lo que sugiere el AUC.
- En Cross-TTS limpio, Wav2Vec2 (AUC 0.921, F1 0.556) y la CNN (0.867, F1 0.000) superan al baseline (0.472, F1 0.000); la generalización sigue dependiendo del motor y del umbral.
- Para las voces del equipo (n = 24), la CNN alcanza AUC 1.000 y F1 0.909; Wav2Vec2, 0.986 y 0.889; el baseline, 0.868 y 0.700.
- El escenario «Limpio · XTTS» no tiene métricas válidas en esta ejecución: `metrics_by_scenario.csv` contiene 133 reales y 0 fakes, por lo que AUC y EER quedan vacíos. No debe interpretarse como rendimiento del modelo; hay que alinear el filtro del escenario con los valores `tts_engine` del manifiesto y volver a evaluar.

### 3. Demo web (`app/`)

```bash
python -m app.app            # http://127.0.0.1:7860
python -m app.app --share    # enlace público temporal para el tribunal
```

Permite subir un audio o grabar con el micrófono. El audio se normaliza igual que el dataset (16 kHz mono, recorte de silencios, pico a 0,95 y ventanas de 4 s; con audios largos se promedian hasta 3 ventanas). La demo muestra el espectrograma Log-Mel que recibe la CNN y la probabilidad de fake de cada modelo.
