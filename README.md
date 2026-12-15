# Detector Forense de Deepfakes de Voz

Tres detectores de voz sintética en español (Random Forest sobre MFCC, CNN 2D sobre espectrogramas Log-Mel y Wav2Vec2 ajustado) evaluados con un protocolo forense. El protocolo separa la robustez al canal (WhatsApp, llamada, ruido) de la generalización a motores de síntesis no vistos. Incluye una demo web que graba tu voz, la clona con XTTS-v2 y comprueba si los modelos detectan el clon.

Proyecto de Inteligencia Artificial, diciembre de 2026.

| Persona | Responsabilidad | Carpetas |
| --- | --- | --- |
| Santi (Persona 1) | Dataset, síntesis TTS, degradaciones y entrenamiento final | `data/` |
| Fabián Ruiz (Persona 2) | Características, baseline y CNN 2D | `features/`, `models/cnn_spectral/`, `notebooks/` |
| Aarón (Persona 3) | Wav2Vec2, evaluación forense, demo y clonación en directo | `models/wav2vec/`, `evaluation/`, `app/` |

## Resultados principales

Test con locutores que no aparecen en entrenamiento: 133 audios reales, 72 de 4 voces de edge-tts que no están en train y 61 clones de XTTS-v2 de los locutores de test (12 de ellos, de las voces del equipo).

**1. Entrenados solo con edge-tts, ningún modelo detecta XTTS-v2** (`evaluation/results_solo_edge/`).

| AUC, audio limpio | Baseline | CNN 2D | Wav2Vec2 |
| --- | --- | --- | --- |
| edge-tts, voces nuevas | 0,956 | 1,000 | 0,999 |
| Clones de XTTS-v2 | 0,215 | 0,460 | 0,570 |

**2. Reentrenados con los dos motores, la CNN 2D es el mejor detector** (`evaluation/results/`).

| EER (menor es mejor) | Baseline | CNN 2D | Wav2Vec2 |
| --- | --- | --- | --- |
| Limpio · edge-tts | 21,3 % | **5,4 %** | 19,1 % |
| Limpio · XTTS-v2 | 32,6 % | **5,1 %** | 19,5 % |
| WhatsApp (Opus 16 kbps) | 31,2 % | **11,7 %** | 21,8 % |
| Llamada (8 kHz) | 53,8 % | 28,6 % | **23,7 %** |
| Ruido (15 dB) | 45,1 % | 40,2 % | **39,1 %** |

**3. En directo** (demo, voz grabada con el micrófono de un portátil, 3 intentos): la CNN nunca marcó la voz real como falsa y detectó el clon en 2 de 3 intentos, y en los 3 tras pasarlo por WhatsApp. Con solo 5 s de voz de referencia no lo detectó.

**Limitaciones:** un detector solo reconoce los motores que ha visto, el ruido deja a los tres modelos cerca del azar, Wav2Vec2 queda mal calibrado con dos motores (marca como falsas muchas voces reales con el umbral de 0,5) y el test tiene pocos locutores. Las tablas completas están en `evaluation/results/metrics_by_scenario.md`.

## Demo: detectar y clonar tu voz

En Windows, desde la raíz del repositorio:

```
.\demo_clonar_voz.bat
```

La primera vez crea el entorno `demo-voz` (Python 3.12, PyTorch 2.8, transformers 4.57, coqui-tts) y descarga XTTS-v2 (~1,8 GB). Después abre http://127.0.0.1:7860.

1. Graba al menos **10 s** de voz en «Audio de entrada»: los tres modelos dan su probabilidad de falso.
2. «Clonar mi voz»: XTTS-v2 dice la frase del cuadro con tu voz (~20–40 s en CPU) y los modelos analizan el clon.
3. «Pasar el clon por WhatsApp»: el mismo clon, comprimido con Opus, analizado otra vez.

En otros sistemas: `python -m app.app` en un entorno con esas versiones. Sin coqui-tts la demo funciona igual, sin el botón de clonar (`--sin-clonador` lo desactiva).

> **Versiones de XTTS-v2.** XTTS-v2 necesita **transformers 4.57** y **PyTorch 2.8**. Con versiones más nuevas falla, y la solución de «parchear» su función `forward` produce clones ininteligibles (ver la incidencia más abajo). No parchees XTTS-v2: fija esas versiones.

## Estructura

```
data/
  build_full_dataset.py      voz real de Multilingual LibriSpeech (es) + normalización
  add_team_voices.py         grabaciones del equipo (solo test)
  fix_fake_audios.py         falsos de edge-tts (10 voces en train/val, 4 nuevas en test)
  anadir_xtts.py             clones de XTTS-v2 de los locutores de cada partición
  create_degraded_test.py    WhatsApp, llamada y ruido sobre el test
  metadata.csv               índice: file_path, label, speaker_id, tts_engine, condition, split
  metadata_solo_edge.csv     índice anterior, solo con edge-tts
  sample/demo/               4 audios de ejemplo para la demo
features/extract_features.py MFCC (40) y Log-Mel (128 × 126)
models/
  cnn_spectral/              baseline_mfcc.joblib, best_cnn.pt, infer.py, reentrenar_cnn_y_baseline.py
  wav2vec/                   model.py, train.py, infer.py, best_w2v.pt (solo capas ajustadas, fp16)
notebooks/02_baseline_y_cnn.ipynb
evaluation/
  predictors.py              registro común: predict(wav_path) -> probabilidad de falso
  evaluate_all.py            escenarios, métricas (AUC, EER, F1…) y figuras
  results/                   modelos finales (edge-tts + XTTS-v2)
  results_solo_edge/         modelos entrenados solo con edge-tts
app/
  app.py                     demo Gradio
  clonador.py                clonación en directo con XTTS-v2
demo_clonar_voz.bat          lanza la demo (Windows)
entrenar_con_xtts.bat        pipeline completo con GPU (Windows)
```

Todos los audios son WAV mono a 16 kHz de exactamente 4 s, con recorte de silencios y pico a 0,95. Ningún locutor real aparece en dos particiones y cada clon queda en la partición de la persona a la que imita. Los audios (`data/processed/`) no se versionan: se comparten aparte como `processed.zip`.

## Reproducir los resultados

Desde la raíz, con `processed.zip` descomprimido dentro de `data/`:

```bash
pip install -r requirements.txt
python data/fix_fake_audios.py                          # falsos de edge-tts (si no vienen en el zip)
python data/anadir_xtts.py                              # clones de XTTS-v2 (GPU recomendada)
python data/create_degraded_test.py                     # WhatsApp, llamada y ruido
python -m evaluation.evaluate_all --recompute --results-dir evaluation/results_solo_edge   # opcional: modelos anteriores
python models/cnn_spectral/reentrenar_cnn_y_baseline.py # baseline y CNN 2D
python -m models.wav2vec.train --epochs 10 --patience 3 # Wav2Vec2
python -m evaluation.evaluate_all --recompute           # métricas y figuras en evaluation/results/
```

`entrenar_con_xtts.bat` ejecuta seguidos los pasos de los clones a la evaluación final, con GPU NVIDIA, en un entorno conda llamado `deepfake-voz` con PyTorch 2.8 (CUDA), transformers 4.57 y coqui-tts. Semillas fijadas a 42. `python -m evaluation.evaluate_all --plots-only` rehace tablas y figuras desde `predictions.csv` sin audios ni modelos.

## Incidencia: los primeros clones de XTTS-v2 eran balbuceo

En la primera versión del dataset, todos los clones de XTTS-v2 eran ininteligibles («no, no, no…», «leco, leco…»). Lo detectamos al transcribir con Whisper: la voz real y edge-tts salían bien, y ninguno de los 27 clones revisados decía su frase. El script de generación sustituía la función `forward` del GPT interno de XTTS para usarlo con un transformers reciente, y lo hacía con las capas de GPT-2 (`transformer.wte`, `position_ids`) en lugar de las de XTTS. Los modelos entrenados con aquellos datos daban AUC 1,0 en validación porque distinguían habla de balbuceo. La lección: una métrica perfecta hay que investigarla antes de celebrarla, y los datos sintéticos hay que verificarlos, no solo los modelos.

## Créditos

PyTorch, Hugging Face Transformers (`facebook/wav2vec2-base`, Whisper), Coqui TTS (XTTS-v2), edge-tts, librosa, scikit-learn, XGBoost, Gradio y FFmpeg. Voz real: Multilingual LibriSpeech (Pratap et al., 2020).
