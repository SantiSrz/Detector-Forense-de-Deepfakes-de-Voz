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
