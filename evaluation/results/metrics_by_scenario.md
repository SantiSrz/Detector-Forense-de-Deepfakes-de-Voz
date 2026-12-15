| Escenario | Modelo | n | AUC | EER | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Limpio · XTTS | Baseline RF (MFCC) | 133 | nan | nan% | 0.000 | 0.985 |
| Limpio · XTTS | CNN 2D (Log-Mel) | 133 | nan | nan% | 0.000 | 1.000 |
| Limpio · XTTS | Wav2Vec2 | 133 | nan | nan% | 0.000 | 0.970 |
| Cross-TTS | Baseline RF (MFCC) | 194 | 0.472 | 49.0% | 0.000 | 0.675 |
| Cross-TTS | CNN 2D (Log-Mel) | 194 | 0.867 | 23.1% | 0.000 | 0.686 |
| Cross-TTS | Wav2Vec2 | 194 | 0.921 | 11.8% | 0.556 | 0.794 |
| Limpio · todo | Baseline RF (MFCC) | 266 | 0.734 | 29.7% | 0.457 | 0.643 |
| Limpio · todo | CNN 2D (Log-Mel) | 266 | 0.939 | 14.3% | 0.650 | 0.741 |
| Limpio · todo | Wav2Vec2 | 266 | 0.963 | 8.3% | 0.829 | 0.850 |
| WhatsApp Opus | Baseline RF (MFCC) | 266 | 0.706 | 35.7% | 0.395 | 0.620 |
| WhatsApp Opus | CNN 2D (Log-Mel) | 266 | 0.946 | 14.3% | 0.388 | 0.620 |
| WhatsApp Opus | Wav2Vec2 | 266 | 0.962 | 10.5% | 0.833 | 0.853 |
| Llamada 8 kHz | Baseline RF (MFCC) | 266 | 0.650 | 35.3% | 0.000 | 0.500 |
| Llamada 8 kHz | CNN 2D (Log-Mel) | 266 | 0.889 | 24.1% | 0.086 | 0.523 |
| Llamada 8 kHz | Wav2Vec2 | 266 | 0.898 | 18.8% | 0.388 | 0.620 |
| Ruido | Baseline RF (MFCC) | 266 | 0.668 | 43.2% | 0.211 | 0.549 |
| Ruido | CNN 2D (Log-Mel) | 266 | 0.636 | 36.5% | 0.667 | 0.500 |
| Ruido | Wav2Vec2 | 266 | 0.771 | 30.8% | 0.000 | 0.500 |
| Voces del equipo | Baseline RF (MFCC) | 24 | 0.868 | 8.3% | 0.700 | 0.750 |
| Voces del equipo | CNN 2D (Log-Mel) | 24 | 1.000 | 0.0% | 0.909 | 0.917 |
| Voces del equipo | Wav2Vec2 | 24 | 0.986 | 12.5% | 0.889 | 0.875 |
