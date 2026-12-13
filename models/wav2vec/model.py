"""Clasificador real/fake sobre audio crudo con un backbone Wav2Vec2 preentrenado.

Arquitectura:
    forma de onda (16 kHz) -> Wav2Vec2 (extractor CNN + N capas Transformer congeladas)
    -> últimas capas Transformer ajustadas -> mean pooling temporal -> Dropout -> Linear -> logit
"""
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

DEFAULT_BACKBONE = "facebook/wav2vec2-base"


def normalize_waveform(wave: torch.Tensor) -> torch.Tensor:
    """Normalización media 0 / varianza 1 por clip (la que espera wav2vec2-base)."""
    mean = wave.mean(dim=-1, keepdim=True)
    std = wave.std(dim=-1, keepdim=True)
    return (wave - mean) / (std + 1e-7)


class Wav2VecClassifier(nn.Module):
    def __init__(
        self,
        backbone: Union[str, Path] = DEFAULT_BACKBONE,
        n_trainable_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(
            str(backbone), apply_spec_augment=False, layerdrop=0.0
        )

        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.n_trainable_layers = n_trainable_layers
        self.freeze_backbone(n_trainable_layers)

    def freeze_backbone(self, n_trainable_layers: int) -> None:
        """Congela el extractor convolucional y todas las capas Transformer salvo las últimas N."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layers
        n = max(0, min(n_trainable_layers, len(layers)))
        for layer in layers[len(layers) - n:]:
            for p in layer.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True) -> "Wav2VecClassifier":
        # Las partes congeladas se quedan siempre en eval (sin dropout) para que sean deterministas.
        super().train(mode)
        if mode:
            self.backbone.eval()
            layers = self.backbone.encoder.layers
            for layer in layers[len(layers) - self.n_trainable_layers:]:
                layer.train()
        return self

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """wave: (B, T) a 16 kHz. Devuelve logits (B,)."""
        hidden = self.backbone(normalize_waveform(wave)).last_hidden_state  # (B, frames, hidden)
        pooled = hidden.mean(dim=1)
        return self.head(pooled).view(-1)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Solo los pesos que se entrenan (capas finales + cabeza): el checkpoint cabe en GitHub."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().half() for k, v in self.state_dict().items() if k in names}
