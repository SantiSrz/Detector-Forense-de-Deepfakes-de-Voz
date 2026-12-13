| Escenario | Modelo | n | AUC | EER | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Limpio · XTTS | Baseline RF (MFCC) | 205 | 0.968 | 9.0% | 0.824 | 0.888 |
| Limpio · XTTS | CNN 2D (Log-Mel) | 205 | 1.000 | 0.0% | 1.000 | 1.000 |
| Limpio · XTTS | Wav2Vec2 | 205 | 1.000 | 0.0% | 1.000 | 1.000 |
| Cross-TTS | Baseline RF (MFCC) | 194 | 0.634 | 41.1% | 0.030 | 0.665 |
| Cross-TTS | CNN 2D (Log-Mel) | 194 | 0.094 | 82.3% | 0.000 | 0.686 |
| Cross-TTS | Wav2Vec2 | 194 | 0.104 | 83.2% | 0.000 | 0.686 |
| Limpio · todo | Baseline RF (MFCC) | 266 | 0.815 | 25.6% | 0.570 | 0.688 |
| Limpio · todo | CNN 2D (Log-Mel) | 266 | 0.584 | 51.9% | 0.702 | 0.771 |
| Limpio · todo | Wav2Vec2 | 266 | 0.589 | 47.0% | 0.702 | 0.771 |
| WhatsApp Opus | Baseline RF (MFCC) | 266 | 0.811 | 25.2% | 0.627 | 0.718 |
| WhatsApp Opus | CNN 2D (Log-Mel) | 266 | 0.604 | 51.5% | 0.682 | 0.748 |
| WhatsApp Opus | Wav2Vec2 | 266 | 0.578 | 47.0% | 0.702 | 0.771 |
| Llamada 8 kHz | Baseline RF (MFCC) | 266 | 0.588 | 44.7% | 0.490 | 0.609 |
| Llamada 8 kHz | CNN 2D (Log-Mel) | 266 | 0.611 | 43.2% | 0.615 | 0.662 |
| Llamada 8 kHz | Wav2Vec2 | 266 | 0.631 | 40.2% | 0.702 | 0.771 |
| Ruido | Baseline RF (MFCC) | 266 | 0.711 | 37.6% | 0.000 | 0.500 |
| Ruido | CNN 2D (Log-Mel) | 266 | 0.496 | 51.5% | 0.000 | 0.500 |
| Ruido | Wav2Vec2 | 266 | 0.760 | 35.3% | 0.669 | 0.586 |
| Voces del equipo | Baseline RF (MFCC) | 24 | 0.608 | 37.5% | 0.118 | 0.375 |
| Voces del equipo | CNN 2D (Log-Mel) | 24 | 1.000 | 0.0% | 1.000 | 1.000 |
| Voces del equipo | Wav2Vec2 | 24 | 1.000 | 0.0% | 1.000 | 1.000 |
