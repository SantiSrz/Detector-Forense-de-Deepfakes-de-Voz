"""Regenera los clones XTTS-v2 del dataset (que salieron como balbuceo) con límite de tiempo.

- Genera primero los clones de test (todos), después val y después train (recortados con
  --val y --train). Si se alcanza --max-minutes, para y sigue con lo que tenga.
- Sobrescribe los mismos archivos de data/processed/fake_xtts/, con la misma frase y con
  hasta 3 grabaciones reales del mismo locutor como referencia.
- Comprueba cada clon con Whisper y lo repite si no dice su frase. Los que siguen sin decirla
  tras --tries intentos se quitan del dataset.
- Reescribe data/metadata.csv solo con los clones regenerados y la misma cantidad de audios
  reales en train y val (clases equilibradas). Test conserva todos los reales y edge-tts.
  El metadata original se guarda en data/metadata_completo.csv.
- Rehace las versiones degradadas (WhatsApp, llamada, ruido) de los clones de test.
- Guarda el progreso en data/processed/fake_xtts/_regenerados.tsv: si se corta, se relanza
  el mismo comando y sigue donde lo dejó.

Uso, desde la raíz del repo y en el entorno "xtts":
    python data/regenerar_xtts.py --limit 3              # prueba rápida
    python data/regenerar_xtts.py --max-minutes 150      # ejecución real
"""
import os

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import difflib
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "data"))

TARGET_SR = 16000
TARGET_SAMPLES = TARGET_SR * 4
META = Path("data/metadata.csv")
META_FULL = Path("data/metadata_completo.csv")
PROGRESS = Path("data/processed/fake_xtts/_regenerados.tsv")
CONDITIONS = ("whatsapp", "phone", "noise")

# Las mismas frases que build_full_dataset.py y add_team_voices.py
TEXTOS_CLONACION = [
    "Verificación de identidad vocal mediante análisis espectral.",
    "Nuevo inicio de sesión desde un dispositivo desconocido.",
    "Detectamos patrones anómalos en las frecuencias altas.",
    "Confirma los últimos cuatro dígitos de tu cuenta.",
    "La síntesis de voz neuronal avanza cada día más.",
    "Revisaremos las métricas en la validación cruzada.",
    "Nunca compartas códigos temporales por teléfono.",
    "El espectrograma muestra la energía acústica.",
    "La compresión móvil elimina información de fase.",
    "Entrenamos una red para detectar voces clonadas.",
    "Evaluamos el clasificador frente a ruido ambiente.",
    "Cada fragmento de audio debe estar normalizado.",
    "La transferencia quedará autorizada tras confirmar.",
    "Las redes profundas extraen patrones de la señal.",
    "Separamos los locutores para evitar fugas de datos.",
    "El análisis revela fallos en la entonación sintética.",
    "Las llamadas limitan el ancho de banda vocal.",
    "Combinamos señales digitales con ciberseguridad.",
    "Mantente a la espera mientras comprobamos tus datos.",
    "La tasa de error permite comparar detectores.",
]
TEXTOS_DEMO = [
    "Verificación de identidad vocal mediante análisis espectral.",
    "Nuevo inicio de sesión desde un dispositivo desconocido.",
    "Confirma los últimos cuatro dígitos de tu cuenta.",
    "La síntesis de voz neuronal avanza cada día más.",
    "Nunca compartas códigos temporales por teléfono.",
    "La transferencia quedará autorizada tras confirmar.",
]


def expected_text(path: str) -> str:
    """Frase que le tocaba a cada clon según el índice de su nombre de archivo."""
    idx = int(re.search(r"_(\d+)\.wav$", path).group(1))
    if "team_" in path:
        return TEXTOS_DEMO[idx % len(TEXTOS_DEMO)]
    return TEXTOS_CLONACION[idx % len(TEXTOS_CLONACION)]


def normalize_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """Igual que build_full_dataset.py: 16 kHz, sin silencios, 4 s, pico 0.95."""
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) > TARGET_SAMPLES:
        y = y[:TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.95
    return y.astype(np.float32)


def norm_text(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()


def load_progress() -> dict:
    """{ruta: similitud} de los clones ya regenerados (nan si no se comprobó)."""
    if not PROGRESS.exists():
        return {}
    out = {}
    for line in PROGRESS.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            p, s = line.split("\t", 1)
            out[p] = float(s)
    return out


def plan(full: pd.DataFrame, n_train: int, n_val: int) -> list:
    """Orden de generación: todo test, luego val y train recortados (muestra fija, seed 42)."""
    fakes = full[(full["tts_engine"] == "xtts_v2") & (full["condition"] == "clean")]
    order = list(fakes[fakes["split"] == "test"]["file_path"])
    for split, n in (("val", n_val), ("train", n_train)):
        sub = fakes[fakes["split"] == split]
        order += list(sub.sample(n=min(n, len(sub)), random_state=42)["file_path"])
    return order


def write_metadata(full: pd.DataFrame, ok: set) -> pd.DataFrame:
    """metadata.csv con los clones válidos y el mismo número de reales en train/val."""
    clean = full["condition"] == "clean"
    is_xtts = full["tts_engine"] == "xtts_v2"
    base_path = full["file_path"].str.replace(r"data/processed/test_degraded/\w+/", "data/processed/fake_xtts/",
                                              regex=True).str.replace(r"_(whatsapp|phone|noise)\.wav$", ".wav",
                                                                      regex=True)
    keep = ~is_xtts | base_path.isin(ok)
    df = full[keep].copy()

    parts = [df[df["split"] == "test"]]
    for split in ("train", "val"):
        s = df[df["split"] == split]
        fakes = s[s["label"] == 1]
        reals = s[s["label"] == 0]
        reals = reals.sample(n=min(len(fakes), len(reals)), random_state=42)
        parts += [fakes, reals]
    out = pd.concat(parts).sort_index()
    out.to_csv(META, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenera los clones XTTS rotos")
    ap.add_argument("--train", type=int, default=200, help="Clones de train a regenerar")
    ap.add_argument("--val", type=int, default=50, help="Clones de val a regenerar")
    ap.add_argument("--max-minutes", type=float, default=150, help="Tiempo máximo generando")
    ap.add_argument("--limit", type=int, default=0, help="Solo N clones (prueba); no toca el metadata")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.6, help="Similitud mínima con la frase esperada")
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")

    if not META_FULL.exists():
        pd.read_csv(META).to_csv(META_FULL, index=False)
        print(f"Copia del metadata original en {META_FULL}")
    full = pd.read_csv(META_FULL)

    reals = full[(full["label"] == 0) & (full["condition"] == "clean")]
    refs = {spk: sorted(g["file_path"])[:3] for spk, g in reals.groupby("speaker_id")}
    spk_of = dict(zip(full["file_path"], full["speaker_id"]))

    progress = load_progress()
    order = plan(full, args.train, args.val)
    todo = [p for p in order if p not in progress]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Plan: {len(order)} clones (test completo, val {args.val}, train {args.train}) | "
          f"ya hechos: {len(order) - len([p for p in order if p not in progress])} | ahora: {len(todo)} | "
          f"límite: {args.max_minutes:.0f} min")

    from TTS.api import TTS
    from transformers import pipeline

    print("Cargando XTTS-v2 (la primera vez descarga ~1,8 GB)...")
    xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device).synthesizer.tts_model
    xtts.eval()
    print("Cargando Whisper para comprobar cada clon...")
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small",
                   device=0 if device == "cuda" else -1)

    latents = {}
    t0 = time.time()
    bar = tqdm(todo, desc="Regenerando XTTS")
    for path in bar:
        if (time.time() - t0) / 60 > args.max_minutes:
            tqdm.write(f"Límite de {args.max_minutes:.0f} min alcanzado: se continúa con lo generado.")
            break
        spk, text = spk_of[path], expected_text(path)
        if spk not in latents:
            latents[spk] = xtts.get_conditioning_latents(audio_path=refs[spk])
        gpt_cond_latent, speaker_embedding = latents[spk]

        best_y, best_s, heard = None, -1.0, ""
        for _ in range(args.tries):
            with torch.inference_mode():
                out = xtts.inference(text=text, language="es", gpt_cond_latent=gpt_cond_latent,
                                     speaker_embedding=speaker_embedding, temperature=0.7,
                                     enable_text_splitting=False)
            y = normalize_audio(np.asarray(out["wav"], dtype=np.float32), 24000)
            got = asr({"raw": y, "sampling_rate": TARGET_SR},
                      generate_kwargs={"language": "spanish", "task": "transcribe", "max_new_tokens": 60})["text"]
            s = similarity(text, got)
            if s > best_s:
                best_y, best_s, heard = y, s, got.strip()
            if s >= args.min_sim:
                break

        sf.write(path, best_y, TARGET_SR, subtype="PCM_16")
        with open(PROGRESS, "a", encoding="utf-8") as fh:
            fh.write(f"{path}\t{best_s:.4f}\n")
        progress[path] = best_s
        if best_s < args.min_sim:
            tqdm.write(f"[descartado] {os.path.basename(path)}: similitud {best_s:.2f} | oído: {heard}")
        sims = [v for v in progress.values() if not np.isnan(v)]
        bar.set_postfix(sim_media=f"{np.mean(sims):.2f}")

    mins = (time.time() - t0) / 60
    sims = np.array([progress[p] for p in order if p in progress])
    print(f"\nTiempo generando: {mins:.1f} min | clones hechos: {len(sims)} de {len(order)}")
    if len(sims):
        print(f"Similitud media con la frase esperada: {sims.mean():.2f} | "
              f"válidos (>= {args.min_sim}): {(sims >= args.min_sim).sum()}")
    if args.limit:
        print("Prueba terminada (--limit): no se ha tocado el metadata.")
        return

    ok = {p for p in order if progress.get(p, -1) >= args.min_sim}
    df = write_metadata(full, ok)
    print("\nNuevo data/metadata.csv:")
    print(df[df["condition"] == "clean"].groupby(["split", "label", "tts_engine"]).size().to_string())

    print("\nRehaciendo las versiones degradadas de los clones de test...")
    from create_degraded_test import degrade_noise, degrade_phone, degrade_whatsapp

    rng = np.random.default_rng(42)
    test_ok = [p for p in order if p in ok and full.loc[full["file_path"] == p, "split"].iloc[0] == "test"]
    for cond in CONDITIONS:
        for p in tqdm(test_ok, desc=f"Degradando ({cond})"):
            out = f"data/processed/test_degraded/{cond}/" + os.path.basename(p).replace(".wav", f"_{cond}.wav")
            if cond == "whatsapp":
                degrade_whatsapp(p, out)
            elif cond == "phone":
                degrade_phone(p, out)
            else:
                degrade_noise(p, out, rng, snr_db=15.0)
    print("Listo: clones XTTS regenerados y metadata actualizado.")


if __name__ == "__main__":
    main()
