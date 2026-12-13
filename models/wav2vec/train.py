"""Entrenamiento del detector Wav2Vec2 (Persona 3).

Uso (desde la raíz del repo):
    python -m models.wav2vec.train
    python -m models.wav2vec.train --epochs 15 --trainable-layers 2 --batch-size 8
    python -m models.wav2vec.train --metadata data/sample/metadata_sample.csv --epochs 2   # prueba rápida

Solo usa las particiones train y val de metadata.csv; test queda intacto para evaluation/.
Guarda models/wav2vec/best_w2v.pt (solo capas entrenadas + cabeza, en float16)
y el historial de entrenamiento en models/wav2vec/.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.extract_features import load_fixed_audio  # noqa: E402
from models.wav2vec.model import DEFAULT_BACKBONE, Wav2VecClassifier  # noqa: E402

OUT_DIR = PROJECT_ROOT / "models" / "wav2vec"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WaveformDataset(Dataset):
    """Carga todos los clips de 4 s en memoria (unos 250 MB para el dataset completo)."""

    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.labels = df["label"].astype(np.float32).to_numpy()
        self.augment = augment
        self.waves = np.stack(
            [load_fixed_audio(PROJECT_ROOT / p) for p in tqdm(df["file_path"], desc="Cargando audio", leave=False)]
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def _augment(self, w: np.ndarray) -> np.ndarray:
        # Aumentos suaves y genéricos (ganancia, desplazamiento, ruido). No imitan Opus ni 8 kHz
        # para no "enseñar" al modelo las degradaciones exactas del test de estrés.
        w = w * np.random.uniform(0.5, 1.0)
        w = np.roll(w, np.random.randint(-1600, 1600))
        if np.random.rand() < 0.3:
            snr_db = np.random.uniform(20, 40)
            p = np.mean(w ** 2) + 1e-10
            w = w + np.random.randn(len(w)).astype(np.float32) * np.sqrt(p / 10 ** (snr_db / 10))
        return w.astype(np.float32)

    def __getitem__(self, idx: int):
        w = self.waves[idx]
        if self.augment:
            w = self._augment(w.copy())
        return torch.from_numpy(w), torch.tensor(self.labels[idx])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    total, probs, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item() * x.size(0)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
    p = np.concatenate(probs)
    y = np.concatenate(labels).astype(int)
    pred = (p >= 0.5).astype(int)
    return {
        "loss": float(total / len(y)),
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
    }


def plot_history(history: List[Dict[str, float]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(h["epoch"], h["train_loss"], marker="o", label="train")
    ax1.plot(h["epoch"], h["val_loss"], marker="o", label="val")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("BCE loss")
    ax1.set_title("Wav2Vec2 – curva de pérdida")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(h["epoch"], h["val_auc"], marker="o", label="ROC-AUC")
    ax2.plot(h["epoch"], h["val_f1"], marker="o", label="F1")
    ax2.set_xlabel("Época")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("Wav2Vec2 – métricas en validación")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrena el clasificador Wav2Vec2 real/fake")
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE,
                    help="facebook/wav2vec2-base (por defecto) o facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--trainable-layers", type=int, default=2,
                    help="Capas Transformer finales que se ajustan; el resto se congela")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=3e-5)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--augment", action="store_true", help="Aumentos suaves de ganancia/desplazamiento/ruido")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT_DIR / "best_w2v.pt"))
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    df = pd.read_csv(PROJECT_ROOT / args.metadata)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    print(f"Train: {len(train_df)} clips | Val: {len(val_df)} clips")

    train_loader = DataLoader(WaveformDataset(train_df, augment=args.augment), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(WaveformDataset(val_df), batch_size=args.batch_size, shuffle=False)

    model = Wav2VecClassifier(args.backbone, n_trainable_layers=args.trainable_layers, dropout=args.dropout).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Parámetros entrenables: {n_train / 1e6:.1f} M de {n_total / 1e6:.1f} M")

    head_params = list(model.head.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr_head}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.lr_backbone})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.BCEWithLogitsLoss()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = (-1.0, float("-inf"))  # mismo criterio que la CNN: (ROC-AUC, -val_loss)
    best_metrics: Dict[str, float] = {}
    history: List[Dict[str, float]] = []
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Época {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_loader.dataset)

        val = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["loss"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                        "val_acc": val["acc"], "val_f1": val["f1"], "val_auc": val["auc"]})

        score = (round(val["auc"], 6) if not np.isnan(val["auc"]) else 0.0, -val["loss"])
        mark = ""
        if score > best_score:
            best_score, best_metrics, no_improve = score, val.copy(), 0
            torch.save({
                "trainable_state_dict": model.trainable_state_dict(),
                "backbone": args.backbone,
                "n_trainable_layers": args.trainable_layers,
                "dropout": args.dropout,
                "sample_rate": 16000,
                "clip_seconds": 4,
                "val_metrics": best_metrics,
                "epoch": epoch,
            }, out_path)
            mark = "  <-- mejor modelo"
        else:
            no_improve += 1

        print(f"Época {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val['loss']:.4f} | "
              f"Acc: {val['acc']:.4f} | F1: {val['f1']:.4f} | AUC: {val['auc']:.4f} | {time.time() - t0:.0f}s{mark}")

        if no_improve >= args.patience:
            print(f"\nEarly Stopping tras {args.patience} épocas sin mejora.")
            break

    pd.DataFrame(history).to_csv(out_path.parent / "training_history.csv", index=False)
    plot_history(history, out_path.parent / "training_curves.png")
    print("\n=== Mejor modelo en validación ===")
    print(f"Wav2Vec2 -> Acc: {best_metrics['acc']:.4f} | F1: {best_metrics['f1']:.4f} | "
          f"ROC-AUC: {best_metrics['auc']:.4f} | Val Loss: {best_metrics['loss']:.4f}")
    print(f"Pesos guardados en {out_path}")


if __name__ == "__main__":
    main()
