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

ROC-AUC por motor TTS y condición de canal (`evaluation/results/metrics_engine_condition.csv`):

| Fakes | Condición | Baseline RF | CNN 2D | Wav2Vec2 |
|---|---|---|---|---|
| XTTS-v2 (visto en train) | Limpio | 0.968 | 1.000 | 1.000 |
| | WhatsApp Opus | 0.968 | 1.000 | 1.000 |
| | Llamada 8 kHz | 0.713 | 0.998 | 1.000 |
| | Ruido | 0.934 | 0.594 | 0.999 |
| edge-tts (Cross-TTS) | Limpio | 0.634 | 0.094 | 0.104 |
| | WhatsApp Opus | 0.625 | 0.138 | 0.079 |
| | Llamada 8 kHz | 0.441 | 0.154 | 0.195 |
| | Ruido | 0.447 | 0.380 | 0.478 |

- Con el motor visto en entrenamiento, los modelos profundos son casi perfectos, y Wav2Vec2 es el único que aguanta todas las degradaciones de canal; la CNN cae con ruido.
- Con un motor nuevo (edge-tts) los dos modelos profundos dan un AUC muy inferior a 0.5: clasifican las voces de edge-tts como más reales que las reales. Han aprendido la firma de XTTS, no un rasgo general de voz sintética. El baseline generaliza algo mejor.
- Con ruido, el umbral fijo de 0.5 deja de estar calibrado (F1 bajo aunque el AUC sea alto), por eso se informa también del EER.
- Las voces del equipo y sus clones XTTS se detectan al 100 % con la CNN y Wav2Vec2 (n = 24).

### 3. Demo web (`app/`)

```bash
python -m app.app            # http://127.0.0.1:7860
python -m app.app --share    # enlace público temporal para el tribunal
```

Permite subir un audio o grabar con el micrófono. El audio se normaliza igual que el dataset (16 kHz mono, recorte de silencios, pico a 0,95 y ventanas de 4 s; con audios largos se promedian hasta 3 ventanas). La demo muestra el espectrograma Log-Mel que recibe la CNN y la probabilidad de fake de cada modelo.
