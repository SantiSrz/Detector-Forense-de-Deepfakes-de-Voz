"""Suite de evaluación forense: compara Baseline RF, CNN 2D y Wav2Vec2 en el test set.

Uso (desde la raíz del repo):
    python -m evaluation.evaluate_all                 # evalúa y genera tablas y gráficas
    python -m evaluation.evaluate_all --recompute     # ignora la caché de predicciones
    python -m evaluation.evaluate_all --metadata data/sample/metadata_sample.csv   # prueba rápida

Escenarios (todos sobre split == test, con locutores que no están en train):
    Limpio · edge-tts  real limpio vs voces de edge-tts que no se usan en train (Argentina, EE. UU.)
    Limpio · XTTS      real limpio vs clones de XTTS-v2 de los propios locutores de test
    Limpio · todo      todo el test sin degradar
    WhatsApp Opus      test completo comprimido con Opus 16 kbps
    Llamada 8 kHz      test completo con banda telefónica y submuestreo a 8 kHz
    Ruido              test completo con ruido añadido
    Voces del equipo   grabaciones propias (team_*) y sus clones, sin degradar

Salidas en evaluation/results/:
    predictions.csv                  probabilidad de cada modelo para cada audio (caché)
    metrics_by_scenario.csv / .md    AUC, EER, F1, accuracy, precisión y recall por modelo y escenario
    metrics_engine_condition.csv     EER y AUC por motor TTS x condición de canal
    figures/*.png                    ROC, EER, F1, heatmaps (escenario y motor x condición) y matrices de confusión

    python -m evaluation.evaluate_all --plots-only   # rehace tablas y gráficas desde predictions.csv
    python -m evaluation.evaluate_all --results-dir evaluation/results_solo_edge   # otra carpeta
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.predictors import MODEL_LABELS, available_predictors  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
THRESHOLD = 0.5

# Paleta categórica validada (orden fijo: cada modelo conserva siempre su color)
MODEL_COLORS = {"baseline": "#257de0", "cnn": "#f47230", "w2v": "#00b894"}
SCENARIO_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

CONDITION_LABELS = {"clean": "Limpio", "whatsapp": "WhatsApp Opus", "phone": "Llamada 8 kHz", "noise": "Ruido"}
ENGINE_LABELS = {"edge_tts": "edge-tts (voces nuevas)", "xtts_v2": "XTTS-v2 (clones de locutores nuevos)"}


def engine_family(engine: str) -> str:
    """edge_tts_ar, edge_tts_us... -> edge_tts; el resto se queda igual."""
    engine = str(engine)
    return "edge_tts" if engine.startswith("edge_tts") else engine


def _is_team(df: pd.DataFrame) -> pd.Series:
    return df["speaker_id"].astype(str).str.strip().str.startswith("team")


def build_scenarios(test: pd.DataFrame) -> Dict[str, pd.Series]:
    clean = test["condition"] == "clean"
    real = test["label"] == 0
    return {
        "Limpio · edge-tts": clean & (real | (test["tts_engine"] == "edge_tts")),
        "Limpio · XTTS": clean & (real | (test["tts_engine"] == "xtts_v2")),
        "Limpio · todo": clean,
        "WhatsApp Opus": test["condition"] == "whatsapp",
        "Llamada 8 kHz": test["condition"] == "phone",
        "Ruido": test["condition"] == "noise",
        "Voces del equipo": clean & _is_team(test),
    }


def compute_eer(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Equal Error Rate: punto donde la tasa de falsos positivos iguala la de falsos negativos."""
    fpr, tpr, thr = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pred = (p >= THRESHOLD).astype(int)
    out = {
        "n": len(y), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "auc": np.nan, "eer": np.nan, "eer_threshold": np.nan,
    }
    if len(np.unique(y)) == 2:
        out["auc"] = roc_auc_score(y, p)
        out["eer"], out["eer_threshold"] = compute_eer(y, p)
    return out


def predict_all(test: pd.DataFrame, predictors: Dict[str, Callable], recompute: bool) -> pd.DataFrame:
    cache = RESULTS_DIR / "predictions.csv"
    out = test.copy()
    if cache.is_file() and not recompute:
        old = pd.read_csv(cache).drop_duplicates("file_path").set_index("file_path")
        for m in predictors:
            if m in old.columns:
                out[m] = out["file_path"].map(old[m])
    for m, fn in predictors.items():
        if m not in out.columns:
            out[m] = np.nan
        todo = out.index[out[m].isna()]
        if len(todo) == 0:
            print(f"{MODEL_LABELS[m]}: predicciones en caché")
            continue
        for i in tqdm(todo, desc=MODEL_LABELS[m]):
            out.at[i, m] = fn(PROJECT_ROOT / out.at[i, "file_path"])
        out.to_csv(cache, index=False)  # se guarda tras cada modelo por si se corta
    return out


# --------------------------------------------------------------------------- gráficas
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    })
    return plt


def plot_roc_by_scenario(df, scenarios, models, out: Path) -> None:
    plt = _style()
    names = [s for s in scenarios if df.loc[scenarios[s], "label"].nunique() == 2]
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows + 0.8), squeeze=False,
                             layout="constrained")
    for ax, s in zip(axes.flat, names):
        sub = df[scenarios[s]]
        ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
        lines = []
        for m in models:
            fpr, tpr, _ = roc_curve(sub["label"], sub[m])
            eer, _ = compute_eer(sub["label"].to_numpy(), sub[m].to_numpy())
            auc = roc_auc_score(sub["label"], sub[m])
            ax.plot(fpr, tpr, lw=2, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            lines.append(f"{MODEL_LABELS[m].split(' (')[0]}: AUC {auc:.3f} · EER {eer * 100:.1f}%")
        ax.text(0.98, 0.03, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                color=TEXT, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, alpha=0.9))
        ax.set_title(f"{s}  (n={len(sub)})")
        ax.set_xlabel("Tasa de falsos positivos")
        ax.set_ylabel("Tasa de verdaderos positivos")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(models))
    fig.suptitle("Curvas ROC por escenario", fontsize=13, x=0.01, ha="left")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_roc_by_model(df, scenarios, models, out_dir: Path) -> None:
    plt = _style()
    names = [s for s in scenarios if df.loc[scenarios[s], "label"].nunique() == 2]
    for m in models:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
        for k, s in enumerate(names):
            sub = df[scenarios[s]]
            fpr, tpr, _ = roc_curve(sub["label"], sub[m])
            eer, _ = compute_eer(sub["label"].to_numpy(), sub[m].to_numpy())
            ax.plot(fpr, tpr, lw=2, color=SCENARIO_COLORS[k], label=f"{s}  (EER {eer * 100:.1f}%)")
        ax.set_title(f"{MODEL_LABELS[m]}: robustez por escenario")
        ax.set_xlabel("Tasa de falsos positivos")
        ax.set_ylabel("Tasa de verdaderos positivos")
        ax.set_aspect("equal")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"roc_{m}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_grouped_bars(table: pd.DataFrame, metric: str, title: str, ylabel: str, out: Path,
                      percent: bool = False) -> None:
    plt = _style()
    piv = table.pivot(index="scenario", columns="model", values=metric)
    piv = piv.reindex([s for s in table["scenario"].unique()])
    models = [m for m in MODEL_COLORS if m in piv.columns]
    x = np.arange(len(piv))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(piv)), 4.6))
    for k, m in enumerate(models):
        vals = piv[m].to_numpy() * (100 if percent else 1)
        bars = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w * 0.9, color=MODEL_COLORS[m],
                      label=MODEL_LABELS[m], edgecolor="white", linewidth=1.5, zorder=3)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}" if percent else f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7, color=TEXT_2)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(models), loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    plt = _style()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    piv = table.pivot(index="model", columns="scenario", values="eer") * 100
    piv = piv.reindex(index=[m for m in MODEL_COLORS if m in piv.index],
                      columns=[s for s in table["scenario"].unique()])
    fig, ax = plt.subplots(figsize=(1.5 * piv.shape[1] + 2, 1.0 * piv.shape[0] + 1.6))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=50, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=20, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([MODEL_LABELS[m] for m in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if v > 28 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("EER (%) · menor es mejor; 50% = azar")
    ax.set_title("EER por modelo y escenario", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusions(df, scenarios, models, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    plt = _style()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    names = list(scenarios)
    fig, axes = plt.subplots(len(models), len(names), figsize=(2.3 * len(names), 2.4 * len(models) + 0.6),
                             squeeze=False)
    for r, m in enumerate(models):
        for c, s in enumerate(names):
            ax = axes[r, c]
            sub = df[scenarios[s]]
            cm = confusion_matrix(sub["label"], (sub[m] >= THRESHOLD).astype(int), labels=[0, 1])
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
            ax.grid(False)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.55 else TEXT)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["real", "fake"] if r == len(models) - 1 else ["", ""])
            ax.set_yticklabels(["real", "fake"] if c == 0 else ["", ""])
            if r == 0:
                ax.set_title(s, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{MODEL_LABELS[m]}\nverdad", fontsize=9)
            if r == len(models) - 1:
                ax.set_xlabel("predicción", fontsize=9)
    fig.suptitle(f"Matrices de confusión (umbral {THRESHOLD}; % normalizado por fila)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_engine_condition(eng: pd.DataFrame, out: Path) -> None:
    """Un panel por motor TTS: AUC de cada modelo en cada condición de canal.
    Separa la robustez al canal (motor visto) del fallo de generalización (motor nuevo)."""
    from matplotlib.colors import LinearSegmentedColormap

    plt = _style()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    engines = [e for e in ENGINE_LABELS if e in eng["tts_engine"].unique()]
    conds = [c for c in CONDITION_LABELS if c in eng["condition"].unique()]
    models = [m for m in MODEL_COLORS if m in eng["model"].unique()]
    fig, axes = plt.subplots(1, len(engines), figsize=(5.2 * len(engines) + 1.5, 1.0 * len(models) + 2.2),
                             squeeze=False, layout="constrained")
    im = None
    for ax, e in zip(axes[0], engines):
        piv = eng[eng["tts_engine"] == e].pivot(index="model", columns="condition", values="auc")
        piv = piv.reindex(index=models, columns=conds)
        im = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([CONDITION_LABELS[c] for c in conds], rotation=20, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in models] if ax is axes[0, 0] else [""] * len(models))
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.6 else TEXT)
        ax.set_title(f"Fakes de {ENGINE_LABELS[e]}", loc="left")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03)
    cb.set_label("ROC-AUC · 1 = perfecto, 0.5 = azar, < 0.5 = invertido")
    fig.suptitle("AUC por motor de síntesis y condición de canal",
                 fontsize=12, x=0.01, ha="left")
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluación forense de los tres detectores")
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--recompute", action="store_true", help="Recalcula todas las predicciones")
    ap.add_argument("--plots-only", action="store_true",
                    help="Rehace tablas y gráficas desde predictions.csv, sin audios ni modelos")
    ap.add_argument("--results-dir", default=None, help="Carpeta de salida (por defecto evaluation/results)")
    args = ap.parse_args()
    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = PROJECT_ROOT / args.results_dir

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    if args.plots_only:
        df = pd.read_csv(RESULTS_DIR / "predictions.csv")
        models = [m for m in MODEL_LABELS if m in df.columns and df[m].notna().all()]
        print(f"Usando predictions.csv: {len(df)} audios, modelos {models}")
    else:
        meta = pd.read_csv(PROJECT_ROOT / args.metadata)
        test = meta[meta["split"] == "test"].reset_index(drop=True)
        missing = [p for p in test["file_path"] if not (PROJECT_ROOT / p).is_file()]
        if missing:
            raise FileNotFoundError(f"Faltan {len(missing)} audios del test (p. ej. {missing[0]}). "
                                    "¿Has descomprimido processed.zip dentro de data/?")
        print(f"Test: {len(test)} audios")

        predictors = available_predictors()
        if not predictors:
            raise RuntimeError("No hay ningún modelo con pesos disponibles")
        df = predict_all(test, predictors, args.recompute)
        models = list(predictors)

    df["tts_engine"] = df["tts_engine"].map(engine_family)
    scenarios = {k: v for k, v in build_scenarios(df).items() if v.sum() > 0}
    rows: List[Dict] = []
    for s, mask in scenarios.items():
        sub = df[mask]
        for m in models:
            rows.append({"scenario": s, "model": m, "model_name": MODEL_LABELS[m],
                         **metrics(sub["label"].to_numpy(), sub[m].to_numpy())})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "metrics_by_scenario.csv", index=False)

    # Desglose motor TTS x condición de canal (cada celda: reales de esa condición vs fakes de ese motor)
    eng_rows = []
    for eng in [e for e in df["tts_engine"].unique() if e != "none"]:
        for cond in df["condition"].unique():
            sub = df[(df["condition"] == cond) & ((df["label"] == 0) | (df["tts_engine"] == eng))]
            if sub["label"].nunique() < 2:
                continue
            for m in models:
                r = metrics(sub["label"].to_numpy(), sub[m].to_numpy())
                eng_rows.append({"tts_engine": eng, "condition": cond, "model": m,
                                 "auc": r["auc"], "eer": r["eer"], "f1": r["f1"], "n": r["n"]})
    eng_df = pd.DataFrame(eng_rows)
    eng_df.to_csv(RESULTS_DIR / "metrics_engine_condition.csv", index=False)

    # Tabla legible para la memoria
    show = table.copy()
    show["Modelo"] = show["model_name"]
    show["Escenario"] = show["scenario"]
    show["AUC"] = show["auc"].map(lambda v: f"{v:.3f}")
    show["EER"] = show["eer"].map(lambda v: f"{v * 100:.1f}%")
    show["F1"] = show["f1"].map(lambda v: f"{v:.3f}")
    show["Accuracy"] = show["accuracy"].map(lambda v: f"{v:.3f}")
    md_cols = ["Escenario", "Modelo", "n", "AUC", "EER", "F1", "Accuracy"]
    lines = ["| " + " | ".join(md_cols) + " |", "|" + "---|" * len(md_cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in md_cols) + " |" for _, r in show.iterrows()]
    (RESULTS_DIR / "metrics_by_scenario.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))

    plot_roc_by_scenario(df, scenarios, models, fig_dir / "roc_por_escenario.png")
    plot_roc_by_model(df, scenarios, models, fig_dir)
    ok = table.dropna(subset=["eer"])
    plot_grouped_bars(ok, "eer", "EER por escenario (menor es mejor)", "EER (%)", fig_dir / "eer_comparativa.png",
                      percent=True)
    plot_grouped_bars(table, "f1", f"F1-Score por escenario (umbral {THRESHOLD})", "F1", fig_dir / "f1_comparativa.png")
    plot_heatmap(ok, fig_dir / "eer_heatmap.png")
    plot_confusions(df, scenarios, models, fig_dir / "matrices_confusion.png")
    if not eng_df.empty:
        plot_engine_condition(eng_df, fig_dir / "auc_motor_condicion.png")
    print(f"\nResultados y gráficas guardados en {RESULTS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
