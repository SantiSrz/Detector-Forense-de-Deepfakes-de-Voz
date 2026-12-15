"""Demo Gradio del Detector Forense de Deepfakes de Voz.

Uso (desde la raíz del repo):
    python -m app.app            # abre http://127.0.0.1:7860
    python -m app.app --share    # además genera un enlace público temporal de Gradio

Sube un audio o graba con el micrófono: se normaliza igual que el dataset (16 kHz mono,
recorte de silencios, pico a 0.95, ventanas de 4 s), se muestra su espectrograma Log-Mel
y se compara la probabilidad de fake de cada modelo disponible.

Demo en directo: con coqui-tts instalado, el botón «Clonar mi voz» genera con XTTS-v2 una frase
con la voz grabada y la analiza igual (ver app/clonador.py). Sin coqui-tts la app funciona igual.
    python -m app.app --sin-clonador   # no carga XTTS-v2
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.predictors import MODEL_LABELS, available_predictors  # noqa: E402
from features.extract_features import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE  # noqa: E402

try:
    from app import clonador  # noqa: E402
except ImportError:  # ejecutado como script: python app/app.py
    import clonador  # noqa: E402

CLIP = SAMPLE_RATE * 4
MAX_WINDOWS = 3  # hasta 12 s de voz; se promedia la probabilidad de cada ventana de 4 s
THRESHOLD = 0.5
MODEL_COLORS = {"baseline": "#257de0", "cnn": "#f47230", "w2v": "#00b894"}

PREDICTORS = available_predictors()
TMP_DIR = Path(tempfile.mkdtemp(prefix="deepfake_demo_"))


def prepare_windows(path: str) -> Tuple[List[Path], np.ndarray, float]:
    """Replica la normalización de data/build_full_dataset.py y corta en ventanas de 4 s."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    duration = len(y) / SAMPLE_RATE
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
        raise gr.Error("El audio está vacío o es solo silencio.")
    y = y / np.max(np.abs(y)) * 0.95

    n = max(1, min(MAX_WINDOWS, len(y) // CLIP))
    windows = []
    for k in range(n):
        seg = y[k * CLIP:(k + 1) * CLIP]
        if len(seg) < CLIP:
            seg = np.pad(seg, (0, CLIP - len(seg)))
        out = TMP_DIR / f"win_{os.getpid()}_{k}.wav"
        sf.write(out, seg.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        windows.append(out)
    first = y[:CLIP] if len(y) >= CLIP else np.pad(y, (0, CLIP - len(y)))
    return windows, first, duration


def spectrogram_figure(audio: np.ndarray):
    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    img = librosa.display.specshow(log_mel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time",
                                   y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Frecuencia (Hz, escala Mel)")
    ax.set_title(f"Espectrograma Log-Mel ({N_MELS} bandas x {log_mel.shape[1]} frames) – entrada de la CNN")
    fig.tight_layout()
    return fig


def results_html(probs: Dict[str, float], n_windows: int, duration: float) -> str:
    rows = []
    for m, p in probs.items():
        fake = p >= THRESHOLD
        verdict = "FAKE" if fake else "REAL"
        badge = "#dc3c3d" if fake else "#0aac23"
        icon = "⚠" if fake else "✓"
        rows.append(f"""
        <div style="margin:10px 0">
          <div style="display:flex;justify-content:space-between;font-size:15px">
            <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;
                  background:{MODEL_COLORS[m]};margin-right:6px"></span><b>{MODEL_LABELS[m]}</b></span>
            <span><b>{p * 100:.1f}%</b> fake &nbsp;
              <span style="background:{badge};color:white;padding:2px 8px;border-radius:4px;font-size:12px">
              {icon} {verdict}</span></span>
          </div>
          <div style="background:#eee;border-radius:4px;height:12px;margin-top:4px;position:relative">
            <div style="background:{MODEL_COLORS[m]};width:{p * 100:.1f}%;height:12px;border-radius:4px"></div>
            <div style="position:absolute;left:50%;top:-3px;height:18px;border-left:2px dashed #666"></div>
          </div>
        </div>""")
    deep = [p for m, p in probs.items() if m != "baseline"] or list(probs.values())
    mean = float(np.mean(deep))
    agree = len({p >= THRESHOLD for p in deep}) == 1
    if agree:
        summary = f"Los modelos profundos coinciden: <b>{'FAKE' if mean >= THRESHOLD else 'REAL'}</b>"
    else:
        summary = "Los modelos profundos <b>no coinciden</b>: resultado no concluyente"
    return f"""
    <div style="font-family:sans-serif">
      <div style="font-size:17px;margin-bottom:6px">{summary}</div>
      <div style="color:#666;font-size:13px">Audio de {duration:.1f} s · {n_windows} ventana(s) de 4 s analizadas ·
        umbral {THRESHOLD:.0%} (línea discontinua)</div>
      {''.join(rows)}
    </div>"""


def analyze(audio_path: str):
    if not audio_path:
        return None, "<i>Sube un audio o graba con el micrófono.</i>"
    if not PREDICTORS:
        raise gr.Error("No hay modelos con pesos disponibles en models/.")
    windows, first, duration = prepare_windows(audio_path)
    probs = {m: float(np.mean([fn(w) for w in windows])) for m, fn in PREDICTORS.items()}
    return spectrogram_figure(first), results_html(probs, len(windows), duration)


DEMO_LABELS = {
    "1_voz_real_equipo.wav": "1 · Voz real de referencia",
    "2_clon_xtts_equipo.wav": "2 · Clon XTTS de esa voz",
    "3_clon_xtts_whatsapp.wav": "3 · El clon tras pasar por WhatsApp",
    "4_fake_edge_tts.wav": "4 · Fake de edge-tts (motor no visto)",
}


def clone_voice(audio_path: str, text: str):
    """Clona la voz grabada con XTTS-v2 y analiza el clon con los tres modelos."""
    if not audio_path:
        raise gr.Error("Primero graba o sube tu voz en «Audio de entrada».")
    try:
        path, secs = clonador.clone(audio_path, text, TMP_DIR)
    except (RuntimeError, ValueError) as exc:
        raise gr.Error(str(exc))
    except Exception as exc:  # noqa: BLE001 - en directo, mejor un aviso que un error mudo
        raise gr.Error(f"XTTS-v2 falló al generar el clon: {type(exc).__name__}: {exc}")
    _, html = analyze(str(path))
    note = f"<div style='color:#666;font-size:13px'>Clon generado con XTTS-v2 en {secs:.0f} s</div>"
    return str(path), note + html, clonador.status()


def clone_whatsapp(clone_path: str):
    """Pasa el clon por una simulación de WhatsApp y lo vuelve a analizar."""
    if not clone_path:
        raise gr.Error("Primero genera un clon.")
    try:
        path = clonador.whatsapp(clone_path, TMP_DIR)
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(str(exc))
    _, html = analyze(str(path))
    note = "<div style='color:#666;font-size:13px'>El mismo clon tras WhatsApp (Opus a 16 kb/s)</div>"
    return str(path), note + html


def examples() -> Tuple[List[List[str]], List[str]]:
    """Audios de data/sample/demo pensados para la presentación; si no están, usa data/sample."""
    demo_dir = PROJECT_ROOT / "data" / "sample" / "demo"
    files = sorted(demo_dir.glob("*.wav"))
    if files:
        return [[str(f)] for f in files], [DEMO_LABELS.get(f.name, f.stem) for f in files]
    out, labels = [], []
    for sub in ("real", "fake"):
        for f in sorted((PROJECT_ROOT / "data" / "sample" / sub).glob("*.wav"))[:2]:
            out.append([str(f)])
            labels.append(f"{sub} · {f.stem}")
    return out, labels


def build_ui() -> gr.Blocks:
    loaded = ", ".join(MODEL_LABELS[m] for m in PREDICTORS) or "ninguno"
    with gr.Blocks(title="Detector Forense de Deepfakes de Voz") as demo:
        gr.Markdown(
            "# Detector Forense de Deepfakes de Voz\n"
            "Sube un archivo o graba tu voz. El audio se normaliza como el dataset de entrenamiento "
            f"(16 kHz mono, ventanas de 4 s) y se analiza con: **{loaded}**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio de entrada")
                btn = gr.Button("Analizar", variant="primary")
                ex, ex_labels = examples()
                if ex:
                    gr.Examples(ex, inputs=audio, example_labels=ex_labels, label="Audios de ejemplo para la demo")
            with gr.Column(scale=1):
                result = gr.HTML("<i>Sube un audio o graba con el micrófono.</i>")
        spec = gr.Plot(label="Espectrograma Log-Mel")
        gr.Markdown(
            "<small>Probabilidad de que el audio sea sintético según cada modelo. El Random Forest sobre MFCC "
            "es la referencia mínima; la CNN 2D analiza el espectrograma y Wav2Vec2 la forma de onda cruda. "
            "Es una demo académica, no una prueba pericial.</small>"
        )
        btn.click(analyze, inputs=audio, outputs=[spec, result])
        audio.change(analyze, inputs=audio, outputs=[spec, result])

        gr.Markdown(
            "## Demo en directo: clona tu voz\n"
            "Graba unos 10 s hablando en «Audio de entrada» y pulsa **Clonar mi voz**: XTTS-v2 dirá la frase "
            "de abajo con tu voz y los modelos analizarán el clon. XTTS-v2 es un motor que no se usó al entrenar."
        )
        status = gr.Markdown(clonador.status())
        with gr.Row():
            with gr.Column(scale=1):
                frase = gr.Textbox(value=clonador.FRASE_POR_DEFECTO, label="Frase que dirá tu clon", lines=2)
                clone_btn = gr.Button("Clonar mi voz", variant="primary")
                wa_btn = gr.Button("Pasar el clon por WhatsApp")
                clone_audio = gr.Audio(type="filepath", label="Clon generado", interactive=False)
                wa_audio = gr.Audio(type="filepath", label="Clon tras WhatsApp", interactive=False)
            with gr.Column(scale=1):
                clone_result = gr.HTML("<i>Aquí aparecerá el análisis del clon.</i>")
                wa_result = gr.HTML("")
        clone_btn.click(clone_voice, inputs=[audio, frase], outputs=[clone_audio, clone_result, status])
        wa_btn.click(clone_whatsapp, inputs=clone_audio, outputs=[wa_audio, wa_result])
        demo.load(clonador.status, outputs=status)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="Enlace público temporal de Gradio")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--sin-clonador", action="store_true", help="No cargar XTTS-v2 para clonar voces")
    args = ap.parse_args()
    if not args.sin_clonador:
        clonador.start_loading()
    build_ui().launch(share=args.share, server_port=args.port)
