"""Registro único de los tres detectores con la misma firma: f(wav_path) -> prob_fake (0.0-1.0).

Lo usan evaluation/evaluate_all.py y app/app.py. Un modelo cuyos pesos no estén en el repo
se omite con un aviso en lugar de romper la evaluación.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import sys
from pathlib import Path
from typing import Callable, Dict, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BASELINE_PATH = PROJECT_ROOT / "models" / "cnn_spectral" / "baseline_mfcc.joblib"
CNN_PATH = PROJECT_ROOT / "models" / "cnn_spectral" / "best_cnn.pt"
W2V_PATH = PROJECT_ROOT / "models" / "wav2vec" / "best_w2v.pt"

# Nombres cortos (columnas de CSV) -> nombres para gráficas
MODEL_LABELS = {
    "baseline": "Baseline RF (MFCC)",
    "cnn": "CNN 2D (Log-Mel)",
    "w2v": "Wav2Vec2",
}

_BASELINE = None


def _load_baseline():
    import warnings

    import joblib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # aviso de versión de scikit-learn al deserializar
        return joblib.load(BASELINE_PATH)


def predict_baseline(wav_path: Union[str, Path]) -> float:
    """Random Forest de Persona 2 sobre los 40 MFCC promediados."""
    global _BASELINE
    import librosa
    import numpy as np
    from features.extract_features import HOP_LENGTH, N_FFT, N_MFCC, SAMPLE_RATE, load_fixed_audio

    if _BASELINE is None:
        _BASELINE = _load_baseline()
    audio = load_fixed_audio(wav_path)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    x = mfcc.mean(axis=1).astype(np.float32).reshape(1, -1)
    pos = list(_BASELINE.classes_).index(1)
    if hasattr(_BASELINE, "estimators_") and hasattr(_BASELINE.estimators_[0], "tree_"):
        # Media de la probabilidad de cada árbol (lo mismo que RandomForest.predict_proba), calculada
        # a mano porque el .joblib es de scikit-learn 1.3 y en versiones >= 1.4 los árboles guardan
        # los valores de hoja en otra escala y predict_proba devuelve números fuera de [0, 1].
        probs = []
        for tree in _BASELINE.estimators_:
            leaf = tree.tree_.value[tree.apply(x)[0], 0]
            probs.append(leaf[pos] / leaf.sum())
        return float(np.mean(probs))
    return float(_BASELINE.predict_proba(x)[0, pos])


def available_predictors(verbose: bool = True) -> Dict[str, Callable[[Union[str, Path]], float]]:
    preds: Dict[str, Callable] = {}
    if BASELINE_PATH.is_file():
        preds["baseline"] = predict_baseline
    elif verbose:
        print(f"[aviso] No está {BASELINE_PATH.name}: se omite el baseline")
    if CNN_PATH.is_file():
        from models.cnn_spectral.infer import predict_cnn
        preds["cnn"] = predict_cnn
    elif verbose:
        print(f"[aviso] No está {CNN_PATH.name}: se omite la CNN")
    if W2V_PATH.is_file():
        from models.wav2vec.infer import predict_w2v
        preds["w2v"] = predict_w2v
    elif verbose:
        print(f"[aviso] No está {W2V_PATH.name}: se omite Wav2Vec2 (entrena con python -m models.wav2vec.train)")
    return preds
