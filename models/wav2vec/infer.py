import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import sys
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.extract_features import load_fixed_audio  # noqa: E402
from models.wav2vec.model import Wav2VecClassifier  # noqa: E402

DEFAULT_CKPT = PROJECT_ROOT / "models" / "wav2vec" / "best_w2v.pt"
_MODEL_CACHE: Optional[Tuple[Wav2VecClassifier, torch.device, dict]] = None


def _load_w2v(ckpt_path: Optional[Union[str, Path]] = None) -> Tuple[Wav2VecClassifier, torch.device, dict]:
    """Carga el backbone preentrenado (se descarga de Hugging Face la primera vez) y le aplica
    las capas finales y la cabeza entrenadas guardadas en best_w2v.pt."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and ckpt_path is None:
        return _MODEL_CACHE

    path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_CKPT
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el checkpoint en {path}. Entrena primero con: python -m models.wav2vec.train"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Wav2VecClassifier(ckpt["backbone"], n_trainable_layers=ckpt["n_trainable_layers"],
                              dropout=ckpt.get("dropout", 0.3))
    state = {k: v.float() for k, v in ckpt["trainable_state_dict"].items()}
    missing = set(state) - set(model.state_dict())
    if missing:
        raise RuntimeError(f"El checkpoint no corresponde al modelo: {sorted(missing)[:5]}")
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    if ckpt_path is None:
        _MODEL_CACHE = (model, device, ckpt)
    return model, device, ckpt


@torch.no_grad()
def predict_w2v(wav_path: Union[str, Path]) -> float:
    """Devuelve la probabilidad [0.0, 1.0] de que el audio sea sintético (fake)."""
    model, device, cfg = _load_w2v()
    audio = load_fixed_audio(wav_path, sample_rate=cfg.get("sample_rate", 16000),
                             clip_seconds=cfg.get("clip_seconds", 4))
    x = torch.from_numpy(audio).float().unsqueeze(0).to(device)  # (1, 64000)
    return float(torch.sigmoid(model(x)).item())


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv")
    val_df = df[df["split"] == "val"]
    real_sample = PROJECT_ROOT / val_df[val_df["label"] == 0]["file_path"].iloc[0]
    fake_sample = PROJECT_ROOT / val_df[val_df["label"] == 1]["file_path"].iloc[0]
    print(f"Audio REAL ({real_sample.name}) -> prob_fake = {predict_w2v(real_sample):.4f}")
    print(f"Audio FAKE ({fake_sample.name}) -> prob_fake = {predict_w2v(fake_sample):.4f}")
