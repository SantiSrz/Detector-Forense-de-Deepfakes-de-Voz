import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

from pathlib import Path
import sys
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


def _find_project_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "features" / "extract_features.py").is_file():
            return folder
    raise FileNotFoundError("No se encontró la raíz del proyecto con features/extract_features.py")


PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.extract_features import wav_to_logmel_tensor


class SpectralCNN(nn.Module):
    def __init__(self, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).view(-1)


_MODEL_CACHE: Optional[Tuple[SpectralCNN, torch.device, dict]] = None


def _load_cnn(ckpt_path: Optional[Union[str, Path]] = None) -> Tuple[SpectralCNN, torch.device, dict]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and ckpt_path is None:
        return _MODEL_CACHE

    resolved_ckpt = (
        Path(ckpt_path)
        if ckpt_path is not None
        else PROJECT_ROOT / "models" / "cnn_spectral" / "best_cnn.pt"
    )
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint del modelo en: {resolved_ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(resolved_ckpt, map_location=device, weights_only=False)

    model = SpectralCNN(dropout=0.4).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if ckpt_path is None:
        _MODEL_CACHE = (model, device, checkpoint)
    return model, device, checkpoint


@torch.no_grad()
def predict_cnn(wav_path: Union[str, Path]) -> float:
    """Devuelve la probabilidad [0.0, 1.0] de que el audio sea sintético (fake)."""
    model, device, cfg = _load_cnn()
    mel = wav_to_logmel_tensor(
        wav_path,
        sample_rate=cfg.get("sample_rate", 16000),
        clip_seconds=cfg.get("clip_seconds", 4),
        n_fft=cfg.get("n_fft", 1024),
        hop_length=cfg.get("hop_length", 512),
        n_mels=cfg.get("n_mels", 128),
    )
    x = mel.unsqueeze(0).to(device)  # (1, 1, 128, 126)
    prob = torch.sigmoid(model(x)).item()
    return float(prob)


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv")
    val_df = df[df["split"] == "val"]
    real_sample = PROJECT_ROOT / val_df[val_df["label"] == 0]["file_path"].iloc[0]
    fake_sample = PROJECT_ROOT / val_df[val_df["label"] == 1]["file_path"].iloc[0]

    print(f"Audio REAL ({real_sample.name}) -> prob_fake = {predict_cnn(real_sample):.4f}")
    print(f"Audio FAKE ({fake_sample.name}) -> prob_fake = {predict_cnn(fake_sample):.4f}")