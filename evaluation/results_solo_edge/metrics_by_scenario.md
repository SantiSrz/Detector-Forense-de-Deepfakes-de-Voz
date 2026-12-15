| Escenario | Modelo | n | AUC | EER | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Limpio · edge-tts | Baseline RF (MFCC) | 205 | 0.956 | 9.4% | 0.713 | 0.839 |
| Limpio · edge-tts | CNN 2D (Log-Mel) | 205 | 1.000 | 0.0% | 0.941 | 0.961 |
| Limpio · edge-tts | Wav2Vec2 | 205 | 0.999 | 0.8% | 0.973 | 0.980 |
| Limpio · XTTS | Baseline RF (MFCC) | 194 | 0.215 | 73.4% | 0.000 | 0.675 |
| Limpio · XTTS | CNN 2D (Log-Mel) | 194 | 0.460 | 52.2% | 0.000 | 0.686 |
| Limpio · XTTS | Wav2Vec2 | 194 | 0.570 | 41.6% | 0.030 | 0.670 |
| Limpio · todo | Baseline RF (MFCC) | 266 | 0.616 | 41.4% | 0.466 | 0.647 |
| Limpio · todo | CNN 2D (Log-Mel) | 266 | 0.752 | 32.7% | 0.650 | 0.741 |
| Limpio · todo | Wav2Vec2 | 266 | 0.802 | 28.6% | 0.695 | 0.759 |
| WhatsApp Opus | Baseline RF (MFCC) | 266 | 0.629 | 41.7% | 0.424 | 0.632 |
| WhatsApp Opus | CNN 2D (Log-Mel) | 266 | 0.766 | 30.8% | 0.407 | 0.628 |
| WhatsApp Opus | Wav2Vec2 | 266 | 0.785 | 31.2% | 0.692 | 0.759 |
| Llamada 8 kHz | Baseline RF (MFCC) | 266 | 0.587 | 40.6% | 0.000 | 0.500 |
| Llamada 8 kHz | CNN 2D (Log-Mel) | 266 | 0.736 | 34.2% | 0.086 | 0.523 |
| Llamada 8 kHz | Wav2Vec2 | 266 | 0.786 | 32.7% | 0.398 | 0.624 |
| Ruido | Baseline RF (MFCC) | 266 | 0.616 | 44.4% | 0.234 | 0.556 |
| Ruido | CNN 2D (Log-Mel) | 266 | 0.596 | 40.6% | 0.667 | 0.500 |
| Ruido | Wav2Vec2 | 266 | 0.647 | 41.4% | 0.000 | 0.500 |
| Voces del equipo | Baseline RF (MFCC) | 24 | 0.118 | 83.3% | 0.000 | 0.458 |
| Voces del equipo | CNN 2D (Log-Mel) | 24 | 0.257 | 66.7% | 0.000 | 0.500 |
| Voces del equipo | Wav2Vec2 | 24 | 0.250 | 70.8% | 0.125 | 0.417 |
