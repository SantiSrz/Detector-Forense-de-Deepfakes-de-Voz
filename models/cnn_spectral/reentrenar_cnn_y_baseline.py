"""Reentrena el baseline (RF/XGBoost sobre MFCC) y la CNN 2D ejecutando tal cual las celdas
de notebooks/02_baseline_y_cnn.ipynb (código de Persona 2), sin abrir Jupyter.

Uso, desde la raíz del repo:
    python models/cnn_spectral/reentrenar_cnn_y_baseline.py

Sobrescribe models/cnn_spectral/baseline_mfcc.joblib y models/cnn_spectral/best_cnn.pt.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

nb = json.loads((ROOT / "notebooks" / "02_baseline_y_cnn.ipynb").read_text(encoding="utf-8"))
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

# Celda 1: extracción de MFCC/Log-Mel + baseline. Celda 2: entrenamiento de la CNN.
for i, title in ((1, "Baseline sobre MFCC"), (2, "CNN 2D sobre Log-Mel")):
    print(f"\n========== {title} (celda {i} del notebook) ==========")
    exec(compile(code_cells[i], f"02_baseline_y_cnn.ipynb[celda {i}]", "exec"), {"__name__": "__main__"})

# El respaldo que reentrenaba el RF con los clones antiguos ya no sirve
for old in (ROOT / "models" / "cnn_spectral").glob("baseline_mfcc_sklearn*.joblib"):
    old.unlink()
    print(f"Borrado {old.name} (entrenado con el dataset antiguo)")
