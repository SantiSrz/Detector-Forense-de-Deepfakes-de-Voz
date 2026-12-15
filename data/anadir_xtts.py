"""Añade clones de XTTS-v2 verificados con Whisper a train, val y test.

Parte del dataset de fix_fake_audios.py (todos los falsos con edge-tts) y lo convierte en un
dataset con dos motores, para que los modelos aprendan a detectar también clones de voces reales:

1. Quita del test los 61 audios antiguos de edge-tts (tts_engine == "edge_tts"): usaban voces
   es-ES y es-MX que también están en train (fuga de voces).
2. Genera clones de XTTS-v2 de los locutores reales de cada partición (cada clon queda en la
   partición de su locutor, así se mantiene la separación por locutor):
     - train y val: la mitad de los falsos pasan a ser clones de XTTS; se quita del metadata la
       misma cantidad de audios de edge-tts para conservar el equilibrio real/falso.
     - test: un clon por cada grabación del equipo y el resto repartido entre los locutores del
       corpus, hasta igualar el número de audios reales.
   Cada clon se transcribe con Whisper y se repite hasta 3 veces si no dice su frase; los que
   no la dicen se descartan. Las frases de test son distintas de las de train y val.
3. Los falsos de edge-tts que llevaban un speaker_id del equipo pasan a "edge_voz_nueva".
4. Quita del metadata las degradaciones del test (se rehacen con create_degraded_test.py).
5. Actualiza los audios de ejemplo de la demo (data/sample/demo).

Uso, desde la raíz del repo, con coqui-tts >= 0.28 y transformers 4.57:
    python data/anadir_xtts.py --limit 3     # prueba: 3 clones, no toca el metadata
    python data/anadir_xtts.py               # todo (se puede interrumpir y relanzar)
    python data/create_degraded_test.py      # después: WhatsApp, llamada y ruido del test
"""
import os

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import difflib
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

TARGET_SR = 16000
TARGET_SAMPLES = TARGET_SR * 4
META = Path("data/metadata.csv")
BACKUP = Path("data/metadata_solo_edge.csv")
OUT_DIR = Path("data/processed/fake_xtts_v2")
PROGRESS = OUT_DIR / "_progreso.tsv"
SEED = 42

# Frases cortas (unos 4 s) para que no queden cortadas al recortar a 4 s
TEXTOS_TEST = [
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
TEXTOS_DEV = [
    "Mañana revisaremos el informe con todo el equipo.",
    "El tren de las ocho llega siempre con retraso.",
    "Necesito que me llames en cuanto salgas de clase.",
    "Hemos reservado una mesa para cuatro personas.",
    "La reunión se ha cambiado al jueves por la tarde.",
    "Recuerda traer los documentos firmados el lunes.",
    "El paquete llegará entre las diez y las doce.",
    "Esta semana hace mucho frío por las mañanas.",
    "Te envío la ubicación del restaurante ahora mismo.",
    "La biblioteca cierra a las nueve de la noche.",
    "Hay que actualizar la contraseña cada tres meses.",
    "He perdido las llaves del coche en el parque.",
    "El médico me ha dado cita para el viernes.",
    "Compra pan y leche cuando vuelvas a casa.",
    "La conferencia empieza dentro de diez minutos.",
    "Hoy hemos terminado el proyecto antes de tiempo.",
    "Mi hermana vive en un piso cerca del centro.",
    "No olvides apagar las luces antes de salir.",
    "El partido se ha suspendido por la lluvia.",
    "Necesito tu respuesta antes del fin de semana.",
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
    """[(ruta, split, speaker_id, [referencias], frase)] — fijo, sin azar."""
    clean = meta[meta["condition"] == "clean"]
    jobs = []
    for split in ("train", "val", "test"):
        reals = clean[(clean["split"] == split) & (clean["label"] == 0)]
        if split == "test":
            n_edge = int(((clean["split"] == "test") & (clean["label"] == 1)
                          & (clean["tts_engine"] != "edge_tts")).sum())
            n_target = max(0, len(reals) - n_edge)
            textos, offset = TEXTOS_TEST, 7
            team = reals[is_team(reals["speaker_id"])].sort_values("file_path")
            for k, (_, r) in enumerate(team.iterrows()):
                if sum(j[1] == "test" for j in jobs) >= n_target:
                    break
                jobs.append((str(OUT_DIR / split / f"xtts_team_{k:02d}.wav"), split, r["speaker_id"],
                             [r["file_path"]], textos[k % len(textos)]))
            corpus = reals[~is_team(reals["speaker_id"])]
        else:
            n_target = len(reals) // 2
            textos, offset = TEXTOS_DEV, 0
            corpus = reals
        spks = sorted(corpus["speaker_id"].unique())
        refs = {s: sorted(corpus[corpus["speaker_id"] == s]["file_path"])[:3] for s in spks}
        k = 0
        while sum(j[1] == split for j in jobs) < n_target and spks:
            s = spks[k % len(spks)]
            jobs.append((str(OUT_DIR / split / f"xtts_{s}_{k:03d}.wav"), split, s, refs[s],
                         textos[(k + offset) % len(textos)]))
            k += 1
    return [(p.replace("\\", "/"), sp, s, r, t) for p, sp, s, r, t in jobs]


def load_progress() -> dict:
    if not PROGRESS.exists():
        return {}
    out = {}
    for line in PROGRESS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p, s = line.split("\t")
            out[p] = float(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Clones XTTS-v2 verificados para train, val y test")
    ap.add_argument("--limit", type=int, default=0, help="Solo N clones (prueba); no toca el metadata")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.6)
    args = ap.parse_args()

    if not BACKUP.exists():
        shutil.copy(META, BACKUP)
        print(f"Copia del metadata original en {BACKUP}")
    base = pd.read_csv(BACKUP)
    missing = [p for p in base[base["condition"] == "clean"]["file_path"]
               if "fake_cross_tts" not in p and not Path(p).is_file()]
    if missing:
        raise SystemExit(f"Faltan {len(missing)} audios (p. ej. {missing[0]}). "
                         "Este script necesita los audios de fix_fake_audios.py en data/processed/.")

    jobs = plan(base)
    for split in ("train", "val", "test"):
        (OUT_DIR / split).mkdir(parents=True, exist_ok=True)
    progress = load_progress()
    todo = [j for j in jobs if j[0] not in progress]
    if args.limit:
        todo = todo[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    per_split = {sp: sum(j[1] == sp for j in jobs) for sp in ("train", "val", "test")}
    print(f"Dispositivo: {device} | clones previstos: {per_split} | ya hechos: {len(jobs) - len([j for j in jobs if j[0] not in progress])} | ahora: {len(todo)}")
    if device == "cpu" and len(todo) > 20:
        print("[aviso] Sin GPU esto tarda horas. Revisa que PyTorch tenga CUDA.")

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
        for path, split, spk, refs, text in tqdm(todo, desc="Clonando con XTTS-v2"):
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
            tqdm.write(f"{best_s:.2f}  {split:5s} {os.path.basename(path)}  | oído: {heard}")
        print(f"Tiempo clonando: {(time.time() - t0) / 60:.1f} min")

    sims = np.array([progress[j[0]] for j in jobs if j[0] in progress])
    ok = [j for j in jobs if progress.get(j[0], -1) >= args.min_sim]
    print(f"\nSimilitud media con la frase esperada: {sims.mean():.2f} | válidos: {len(ok)} de {len(sims)}")
    if args.limit:
        print("Prueba terminada (--limit): no se ha tocado el metadata. "
              "Si la similitud es > 0.8, lanza el script sin --limit.")
        return
    if len(ok) < len(jobs):
        print(f"[aviso] {len(jobs) - len(ok)} clones no dicen su frase y se quedan fuera del dataset.")

    # Metadata: solo audio limpio (las degradaciones se rehacen), sin el Cross-TTS antiguo
    meta = base[(base["tts_engine"] != "edge_tts") & (base["condition"] == "clean")].copy()
    meta.loc[(meta["label"] == 1) & is_team(meta["speaker_id"]), "speaker_id"] = "edge_voz_nueva"
    # En train y val, tantos edge-tts fuera como clones válidos dentro (repartido entre voces)
    rng = np.random.default_rng(SEED)
    drop = []
    for split in ("train", "val"):
        n_ok = sum(j[1] == split for j in ok)
        edge = meta[(meta["split"] == split) & (meta["label"] == 1)]
        ranked = []
        for eng in sorted(edge["tts_engine"].unique()):
            idx = list(edge.index[edge["tts_engine"] == eng])
            rng.shuffle(idx)
            ranked += [(r, eng, i) for r, i in enumerate(idx)]
        drop += [i for _, _, i in sorted(ranked)[:n_ok]]
    meta = meta.drop(index=drop)
    new_rows = pd.DataFrame([{"file_path": p, "label": 1, "speaker_id": s, "tts_engine": "xtts_v2",
                              "condition": "clean", "split": sp} for p, sp, s, _, _ in ok])
    meta = pd.concat([meta, new_rows[meta.columns]], ignore_index=True)
    meta.to_csv(META, index=False)
    print("\nNuevo data/metadata.csv (audio limpio; falta create_degraded_test.py):")
    print(meta.groupby(["split", "label", "tts_engine"]).size().to_string())

    # Audios de ejemplo de la demo: voz real del equipo, su clon y una voz de edge-tts del test
    team_ok = [p for p, sp, _, _, _ in ok if "xtts_team_" in p]
    team_real = sorted(base[(base["label"] == 0) & is_team(base["speaker_id"])
                            & (base["condition"] == "clean")]["file_path"])
    edge_test = sorted(meta[(meta["split"] == "test") & meta["tts_engine"].str.startswith("edge_tts")]["file_path"])
    if team_ok and team_real and edge_test:
        clone = team_ok[0]
        k = int(re.search(r"_(\d+)\.wav$", clone).group(1))
        demo = Path("data/sample/demo")
        demo.mkdir(parents=True, exist_ok=True)
        shutil.copy(team_real[k], demo / "1_voz_real_equipo.wav")
        shutil.copy(clone, demo / "2_clon_xtts_equipo.wav")
        shutil.copy(edge_test[0], demo / "4_fake_edge_tts.wav")
        try:
            sys.path.insert(0, str(ROOT / "data"))
            from create_degraded_test import degrade_whatsapp

            degrade_whatsapp(clone, str(demo / "3_clon_xtts_whatsapp.wav"))
        except Exception as exc:  # noqa: BLE001
            print(f"[aviso] No se pudo rehacer 3_clon_xtts_whatsapp.wav: {exc}")
        print("Audios de ejemplo de la demo actualizados en data/sample/demo/")
    print("\nListo. Siguiente paso: python data/create_degraded_test.py")


if __name__ == "__main__":
    main()
