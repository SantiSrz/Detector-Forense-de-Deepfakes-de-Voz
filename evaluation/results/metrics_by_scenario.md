| Escenario | Modelo | n | AUC | EER | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Limpio · XTTS | Baseline RF (MFCC) | 165 | 0.851 | 18.0% | 0.525 | 0.824 |
| Limpio · XTTS | CNN 2D (Log-Mel) | 165 | 1.000 | 0.0% | 1.000 | 1.000 |
| Limpio · XTTS | Wav2Vec2 | 165 | 0.994 | 1.5% | 0.928 | 0.970 |
| Cross-TTS | Baseline RF (MFCC) | 194 | 0.589 | 45.9% | 0.259 | 0.675 |
| Cross-TTS | CNN 2D (Log-Mel) | 194 | 0.349 | 63.9% | 0.000 | 0.686 |
| Cross-TTS | Wav2Vec2 | 194 | 0.892 | 14.5% | 0.350 | 0.732 |
| Limpio · todo | Baseline RF (MFCC) | 266 | 0.760 | 33.8% | 0.589 | 0.680 |
| Limpio · todo | CNN 2D (Log-Mel) | 266 | 0.699 | 37.2% | 0.663 | 0.748 |
| Limpio · todo | Wav2Vec2 | 266 | 0.945 | 10.9% | 0.762 | 0.801 |
| WhatsApp Opus | Baseline RF (MFCC) | 266 | 0.722 | 31.2% | 0.451 | 0.624 |
| WhatsApp Opus | CNN 2D (Log-Mel) | 266 | 0.704 | 37.6% | 0.637 | 0.726 |
| WhatsApp Opus | Wav2Vec2 | 266 | 0.957 | 9.8% | 0.768 | 0.805 |
| Llamada 8 kHz | Baseline RF (MFCC) | 266 | 0.411 | 57.5% | 0.434 | 0.402 |
| Llamada 8 kHz | CNN 2D (Log-Mel) | 266 | 0.560 | 47.4% | 0.364 | 0.553 |
| Llamada 8 kHz | Wav2Vec2 | 266 | 0.890 | 16.5% | 0.533 | 0.677 |
| Ruido | Baseline RF (MFCC) | 266 | 0.607 | 44.4% | 0.162 | 0.534 |
| Ruido | CNN 2D (Log-Mel) | 266 | 0.790 | 27.8% | 0.667 | 0.500 |
| Ruido | Wav2Vec2 | 266 | 0.720 | 37.6% | 0.667 | 0.500 |
| Voces del equipo | Baseline RF (MFCC) | 24 | 0.663 | 29.2% | 0.643 | 0.583 |
| Voces del equipo | CNN 2D (Log-Mel) | 24 | 0.993 | 8.3% | 0.957 | 0.958 |
| Voces del equipo | Wav2Vec2 | 24 | 0.896 | 16.7% | 0.857 | 0.833 |
