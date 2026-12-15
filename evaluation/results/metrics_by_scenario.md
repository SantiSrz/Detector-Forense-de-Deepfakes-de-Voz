| Escenario | Modelo | n | AUC | EER | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Limpio · edge-tts | Baseline RF (MFCC) | 205 | 0.837 | 21.3% | 0.685 | 0.780 |
| Limpio · edge-tts | CNN 2D (Log-Mel) | 205 | 0.983 | 5.4% | 0.901 | 0.927 |
| Limpio · edge-tts | Wav2Vec2 | 205 | 0.879 | 19.1% | 0.592 | 0.537 |
| Limpio · XTTS | Baseline RF (MFCC) | 194 | 0.704 | 32.6% | 0.491 | 0.711 |
| Limpio · XTTS | CNN 2D (Log-Mel) | 194 | 0.991 | 5.1% | 0.901 | 0.933 |
| Limpio · XTTS | Wav2Vec2 | 194 | 0.856 | 19.5% | 0.529 | 0.495 |
| Limpio · todo | Baseline RF (MFCC) | 266 | 0.776 | 27.4% | 0.658 | 0.703 |
| Limpio · todo | CNN 2D (Log-Mel) | 266 | 0.987 | 4.9% | 0.937 | 0.936 |
| Limpio · todo | Wav2Vec2 | 266 | 0.869 | 20.7% | 0.711 | 0.620 |
| WhatsApp Opus | Baseline RF (MFCC) | 266 | 0.724 | 31.2% | 0.630 | 0.673 |
| WhatsApp Opus | CNN 2D (Log-Mel) | 266 | 0.952 | 11.7% | 0.832 | 0.808 |
| WhatsApp Opus | Wav2Vec2 | 266 | 0.856 | 21.8% | 0.719 | 0.639 |
| Llamada 8 kHz | Baseline RF (MFCC) | 266 | 0.451 | 53.8% | 0.137 | 0.526 |
| Llamada 8 kHz | CNN 2D (Log-Mel) | 266 | 0.809 | 28.6% | 0.674 | 0.530 |
| Llamada 8 kHz | Wav2Vec2 | 266 | 0.815 | 23.7% | 0.500 | 0.654 |
| Ruido | Baseline RF (MFCC) | 266 | 0.550 | 45.1% | 0.520 | 0.541 |
| Ruido | CNN 2D (Log-Mel) | 266 | 0.634 | 40.2% | 0.667 | 0.500 |
| Ruido | Wav2Vec2 | 266 | 0.622 | 39.1% | 0.015 | 0.496 |
| Voces del equipo | Baseline RF (MFCC) | 24 | 0.847 | 16.7% | 0.632 | 0.708 |
| Voces del equipo | CNN 2D (Log-Mel) | 24 | 0.993 | 8.3% | 0.923 | 0.917 |
| Voces del equipo | Wav2Vec2 | 24 | 0.924 | 16.7% | 0.727 | 0.625 |
