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

### Añadir muestras clonadas con XTTS-v2

Desde la raíz del repositorio y con el entorno Conda `deepfake-voz` activo (CUDA, `ffmpeg` y el snapshot local de XTTS-v2 disponibles):

```powershell
C:\Users\santi\miniconda3\envs\deepfake-voz\python.exe data\add_xtts_samples.py
```

El script reemplaza 160 fakes limpios de `train`, 32 de `val` y 32 de `test`, conserva su referencia real y regenera las copias degradadas seleccionadas de test. Actualiza `tts_engine` sin cambiar el tamaño ni el balance del manifiesto.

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

`evaluation/predictors.py` reúne los tres modelos con la firma `f(wav_path) -> float` y omite cualquiera cuyos pesos no estén disponibles. El baseline actual se reentrenó con 200 árboles, `random_state=42` y el split train; `scikit-learn` ejecuta este Random Forest en CPU.

#### Resultados en test

Resultados de la última ejecución de `evaluation.evaluate_all --recompute`. «Limpio · XTTS» contiene 133 audios reales y las 32 muestras clonadas de test; las métricas completas por escenario y condición están en los CSV indicados arriba.

| Escenario | n | Modelo | ROC-AUC | EER | F1 (umbral 0,5) | Accuracy |
|---|---:|---|---:|---:|---:|---:|
| Limpio · XTTS | 165 | Baseline RF | 0.851 | 0.180 | 0.525 | 0.824 |
| Limpio · XTTS | 165 | CNN 2D | 1.000 | 0.000 | 1.000 | 1.000 |
| Limpio · XTTS | 165 | Wav2Vec2 | 0.994 | 0.015 | 0.928 | 0.970 |
| Limpio · todo | 266 | Baseline RF | 0.760 | 0.338 | 0.589 | 0.680 |
| Limpio · todo | 266 | CNN 2D | 0.699 | 0.372 | 0.663 | 0.748 |
| Limpio · todo | 266 | Wav2Vec2 | 0.945 | 0.109 | 0.762 | 0.801 |

En las 32 clonaciones XTTS limpias, CNN y Wav2Vec2 muestran alta discriminación; el baseline también supera el azar por AUC, aunque su F1 al umbral fijo es menor. AUC y F1 miden aspectos distintos y el resultado debe interpretarse considerando el tamaño reducido del subconjunto XTTS de test.

### 3. Demo web (`app/`)

```bash
python -m app.app            # http://127.0.0.1:7860
python -m app.app --share    # enlace público temporal para el tribunal
```

Permite subir un audio o grabar con el micrófono. El audio se normaliza igual que el dataset (16 kHz mono, recorte de silencios, pico a 0,95 y ventanas de 4 s; con audios largos se promedian hasta 3 ventanas). La demo muestra el espectrograma Log-Mel que recibe la CNN y la probabilidad de fake de cada modelo.
