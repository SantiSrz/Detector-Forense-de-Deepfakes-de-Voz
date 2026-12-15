"""Clonación de voz en directo para la demo: XTTS-v2 genera una frase con la voz grabada.

Se carga en segundo plano al arrancar la app (tarda ~30 s y la primera vez descarga ~1,8 GB),
así en clase solo se espera la generación del clon. Si coqui-tts no está instalado, la app
funciona igual y el botón de clonar avisa en vez de fallar.

Instalación (Python 3.10–3.12):  pip install "coqui-tts>=0.28"
"""
import os

os.environ.setdefault("COQUI_TOS_AGREED", "1")

import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

XTTS_SR = 24000
OUT_SR = 16000
FRASE_POR_DEFECTO = "Hola, soy yo. Necesito que me hagas una transferencia urgente, luego te lo explico."

_model = None
_device = "cpu"
_error: Optional[str] = None
_loaded = threading.Event()
_thread: Optional[threading.Thread] = None


def _load() -> None:
    global _model, _device, _error
    try:
        import torch
        from TTS.api import TTS

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        print(f"[clonador] Cargando XTTS-v2 en {_device} (la primera vez descarga ~1,8 GB)...")
        model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(_device).synthesizer.tts_model
        model.eval()
        _model = model
        print(f"[clonador] XTTS-v2 listo en {time.time() - t0:.0f} s")
    except ImportError as exc:
        _error = (f"XTTS-v2 no se puede importar en este entorno ({exc}). "
                  "Necesita pip install \"coqui-tts>=0.28\" con Python 3.10–3.12.")
    except Exception as exc:  # noqa: BLE001 - cualquier fallo deja la app funcionando sin clonador
        _error = f"No se pudo cargar XTTS-v2: {exc}"
    finally:
        if _error:
            print(f"[clonador] {_error}")
        _loaded.set()


def start_loading() -> None:
    """Empieza a cargar XTTS-v2 en segundo plano (llamar una vez al arrancar la app)."""
    global _thread
    if _thread is None:
        _thread = threading.Thread(target=_load, daemon=True)
        _thread.start()


def status() -> str:
    if not _loaded.is_set():
        return "Cargando XTTS-v2 en segundo plano…" if _thread else "Clonador desactivado."
    if _model is None:
        return _error or "Clonador no disponible."
    return f"XTTS-v2 listo ({'GPU' if _device == 'cuda' else 'CPU'})."


def clone(reference_path: str, text: str, out_dir: Path) -> Tuple[Path, float]:
    """Genera `text` con la voz de `reference_path`. Devuelve (wav a 16 kHz, segundos tardados)."""
    if _thread is None:
        start_loading()
    _loaded.wait()
    if _model is None:
        raise RuntimeError(_error or "Clonador no disponible.")
    text = (text or "").strip() or FRASE_POR_DEFECTO

    # Referencia limpia: mono, sin silencios, pico 0,95 (XTTS rinde mejor con 6–15 s de voz)
    y, sr = librosa.load(reference_path, sr=XTTS_SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < XTTS_SR * 2:
        raise ValueError("La grabación es demasiado corta: graba al menos 5 segundos hablando.")
    y = y[: XTTS_SR * 15] / (np.max(np.abs(y)) + 1e-9) * 0.95
    ref = out_dir / f"ref_{int(time.time() * 1000)}.wav"
    sf.write(ref, y.astype(np.float32), XTTS_SR)

    import torch

    t0 = time.time()
    with torch.inference_mode():
        gpt_cond_latent, speaker_embedding = _model.get_conditioning_latents(audio_path=[str(ref)])
        out = _model.inference(text=text, language="es", gpt_cond_latent=gpt_cond_latent,
                               speaker_embedding=speaker_embedding, temperature=0.7)
    wav = np.asarray(out["wav"], dtype=np.float32)
    wav = librosa.resample(wav, orig_sr=XTTS_SR, target_sr=OUT_SR)
    wav = wav / (np.max(np.abs(wav)) + 1e-9) * 0.95
    path = out_dir / f"clon_{int(time.time() * 1000)}.wav"
    sf.write(path, wav, OUT_SR, subtype="PCM_16")
    return path, time.time() - t0


def _ffmpeg_candidates() -> list:
    exes = []
    try:  # binario estático, evita choques de DLL con el ffmpeg de conda en Windows
        import imageio_ffmpeg
        exes.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("ffmpeg"):
        exes.append(shutil.which("ffmpeg"))
    return exes


def whatsapp(in_path: str, out_dir: Path) -> Path:
    """Simula una nota de voz de WhatsApp: Opus a 16 kb/s, como data/create_degraded_test.py,
    pero sin recortar a 4 s para conservar la frase entera."""
    stamp = int(time.time() * 1000)
    ogg = out_dir / f"whatsapp_{stamp}.ogg"
    out = out_dir / f"whatsapp_{stamp}.wav"
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "check": True}
    done = False
    for exe in _ffmpeg_candidates():
        try:
            subprocess.run([exe, "-y", "-i", str(in_path), "-c:a", "libopus", "-b:a", "16k",
                            "-ar", "16000", "-ac", "1", str(ogg)], **quiet)
            subprocess.run([exe, "-y", "-i", str(ogg), "-ar", str(OUT_SR), "-ac", "1", str(out)], **quiet)
            done = True
            break
        except (subprocess.CalledProcessError, OSError):
            continue
    if not done:  # sin ffmpeg útil: Opus con libsndfile (~16-19 kb/s)
        y, sr = sf.read(str(in_path), dtype="float32")
        if sr != OUT_SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=OUT_SR)
        sf.write(ogg, y, OUT_SR, format="OGG", subtype="OPUS", compression_level=0.96)
        y, _ = sf.read(ogg, dtype="float32")
        sf.write(out, y, OUT_SR, subtype="PCM_16")
    ogg.unlink(missing_ok=True)
    y, _ = sf.read(out, dtype="float32")
    sf.write(out, y / (np.max(np.abs(y)) + 1e-9) * 0.95, OUT_SR, subtype="PCM_16")
    return out
