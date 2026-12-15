"""Añade al test un motor no visto: clones de XTTS-v2 de los locutores de test, verificados con Whisper.

Parte del dataset de `fix_fake_audios.py` (train, val y parte del test con voces de edge-tts) y:

1. Quita del test los 61 audios antiguos de edge-tts (`tts_engine == "edge_tts"`): usaban las voces
   es-ES Alvaro/Elvira y es-MX Dalia/Jorge, que ahora también están en train (fuga de voces).
2. Genera clones de XTTS-v2 de los locutores de test: uno por cada grabación del equipo y el resto
   repartido entre los locutores del corpus. Cada clon se transcribe con Whisper y se repite hasta
   3 veces si no dice su frase; los que no la dicen se descartan.
3. Los falsos de edge-tts que llevaban un speaker_id del equipo pasan a "edge_voz_nueva": no son
   vuestras voces, así que no deben contar en el escenario "Voces del equipo".
4. Regenera las degradaciones (WhatsApp, llamada, ruido) de todo el test con create_degraded_test.py.
5. Actualiza los audios de ejemplo de la demo (data/sample/demo).

Uso, desde la raíz del repo, en un entorno con coqui-tts >= 0.28:
    python data/generar_test_xtts.py --limit 2     # prueba: 2 clones, no toca el metadata
    python data/generar_test_xtts.py               # todo (61 clones)
"""
import os

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import difflib
import glob
import re
import shutil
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
BACKUP = Path("data/metadata_antes_test_xtts.csv")
OUT_DIR = Path("data/processed/fake_test_xtts")
PROGRESS = OUT_DIR / "_progreso.tsv"
N_TOTAL = 61

# Frases cortas (unos 4 s) para que no queden cortadas al recortar a 4 s
TEXTOS = [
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


def is_team(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.startswith("team")


def plan(meta: pd.DataFrame) -> list:
    """[(ruta de salida, speaker_id, [audios de referencia], frase)] — fijo, sin azar."""
    reals = meta[(meta["split"] == "test") & (meta["label"] == 0) & (meta["condition"] == "clean")]
    jobs = []
    team = reals[is_team(reals["speaker_id"])].sort_values("file_path")
    for k, (_, r) in enumerate(team.iterrows()):
        jobs.append((str(OUT_DIR / f"xtts_team_{k:02d}.wav"), r["speaker_id"], [r["file_path"]],
                     TEXTOS[k % len(TEXTOS)]))
    corpus = reals[~is_team(reals["speaker_id"])]
    spks = sorted(corpus["speaker_id"].unique())
    refs = {s: sorted(corpus[corpus["speaker_id"] == s]["file_path"])[:3] for s in spks}
    k = 0
    while len(jobs) < N_TOTAL:
        s = spks[k % len(spks)]
        jobs.append((str(OUT_DIR / f"xtts_{s}_{k:03d}.wav"), s, refs[s], TEXTOS[(k + 7) % len(TEXTOS)]))
        k += 1
    return [(p.replace("\\", "/"), s, r, t) for p, s, r, t in jobs]


def load_progress() -> dict:
    if not PROGRESS.exists():
        return {}
    out = {}
    for line in PROGRESS.read_text(encoding="utf-8").splitlines():
        p, s = line.split("\t")
        out[p] = float(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Clones XTTS-v2 verificados para el test")
    ap.add_argument("--limit", type=int, default=0, help="Solo N clones (prueba); no toca el metadata")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.6)
    args = ap.parse_args()

    if not BACKUP.exists():
        shutil.copy(META, BACKUP)
        print(f"Copia del metadata en {BACKUP}")
    base = pd.read_csv(BACKUP)
    missing = [p for p in base[base["condition"] == "clean"]["file_path"]
               if "fake_cross_tts" not in p and not Path(p).is_file()]
    if missing:
        raise SystemExit(f"Faltan {len(missing)} audios (p. ej. {missing[0]}). "
                         "Este script necesita los audios de fix_fake_audios.py en data/processed/.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = plan(base)
    progress = load_progress()
    todo = [j for j in jobs if j[0] not in progress]
    if args.limit:
        todo = todo[: args.limit]

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device} | clones previstos: {len(jobs)} | ya hechos: {len(jobs) - len([j for j in jobs if j[0] not in progress])} | ahora: {len(todo)}")

    if todo:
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
        for path, spk, refs, text in tqdm(todo, desc="Clonando con XTTS-v2"):
            key = (spk, tuple(refs))
            if key not in latents:
                latents[key] = xtts.get_conditioning_latents(audio_path=refs)
            gpt_cond_latent, speaker_embedding = latents[key]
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
            tqdm.write(f"{best_s:.2f}  {os.path.basename(path)}  | oído: {heard}")
        print(f"Tiempo clonando: {(time.time() - t0) / 60:.1f} min")

    sims = np.array([progress[j[0]] for j in jobs if j[0] in progress])
    ok = [j for j in jobs if progress.get(j[0], -1) >= args.min_sim]
    print(f"\nSimilitud media con la frase esperada: {sims.mean():.2f} | válidos: {len(ok)} de {len(sims)}")
    if args.limit:
        print("Prueba terminada (--limit): no se ha tocado el metadata. Si la similitud es > 0.8, lanza el script sin --limit.")
        return
    if len(ok) < len(jobs):
        print(f"[aviso] {len(jobs) - len(ok)} clones no dicen su frase y se quedan fuera del dataset.")

    # Metadata: fuera el Cross-TTS antiguo y las degradaciones (se rehacen), dentro los clones válidos
    meta = base[(base["tts_engine"] != "edge_tts") & (base["condition"] == "clean")].copy()
    edge_team = (meta["label"] == 1) & is_team(meta["speaker_id"])
    meta.loc[edge_team, "speaker_id"] = "edge_voz_nueva"
    new_rows = pd.DataFrame([{"file_path": p, "label": 1, "speaker_id": s, "tts_engine": "xtts_v2",
                              "condition": "clean", "split": "test"} for p, s, _, _ in ok])
    meta = pd.concat([meta, new_rows[meta.columns]], ignore_index=True)
    meta.to_csv(META, index=False)
    print("\nNuevo data/metadata.csv (audio limpio):")
    print(meta.groupby(["split", "label", "tts_engine"]).size().to_string())

    print("\nRegenerando las degradaciones de todo el test...")
    for f in glob.glob("data/processed/test_degraded/*/*.wav"):
        os.remove(f)
    import create_degraded_test

    create_degraded_test.main()

    # Audios de ejemplo de la demo: voz real del equipo, su clon, el clon por WhatsApp y edge-tts
    team_ok = [p for p, s, _, _ in ok if "xtts_team_" in p]
    team_real = sorted(base[(base["label"] == 0) & is_team(base["speaker_id"])]["file_path"])
    edge_test = sorted(meta[(meta["split"] == "test") & meta["tts_engine"].str.startswith("edge_tts")]["file_path"])
    if team_ok and team_real and edge_test:
        clone = team_ok[0]
        k = int(re.search(r"_(\d+)\.wav$", clone).group(1))
        demo = Path("data/sample/demo")
        demo.mkdir(parents=True, exist_ok=True)
        shutil.copy(team_real[k], demo / "1_voz_real_equipo.wav")
        shutil.copy(clone, demo / "2_clon_xtts_equipo.wav")
        shutil.copy(f"data/processed/test_degraded/whatsapp/{Path(clone).stem}_whatsapp.wav",
                    demo / "3_clon_xtts_whatsapp.wav")
        shutil.copy(edge_test[0], demo / "4_fake_edge_tts.wav")
        print("Audios de ejemplo de la demo actualizados en data/sample/demo/")
    print("\nListo.")


if __name__ == "__main__":
    main()
