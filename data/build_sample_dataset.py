import asyncio
import io
import os
import subprocess
import edge_tts
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset
from tqdm import tqdm

# Contrato estándar del equipo
TARGET_SR = 16000
TARGET_DURATION = 4.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION)
SAMPLE_DIR = "data/sample"

FRASES_SINTETICAS = [
    "El sistema de autenticación biométrica ha verificado la identidad del usuario correctamente.",
    "La transferencia bancaria se realizará mañana por la mañana a primera hora.",
    "Los modelos de aprendizaje profundo requieren datos limpios y bien balanceados.",
    "Por favor, confirma el código de seguridad que acabamos de enviar a tu teléfono.",
    "El análisis espectral revela diferencias sutiles en las frecuencias altas de la voz.",
    "Mañana tenemos reunión de seguimiento para revisar el avance del proyecto final.",
    "La inteligencia artificial aplicada a la ciberseguridad permite detectar anomalías.",
    "No compartas tus contraseñas ni tus claves de acceso con ninguna persona externa.",
    "El procesamiento de señales de audio utiliza transformadas rápidas de Fourier.",
    "Hemos detectado un intento de acceso no autorizado desde una dirección desconocida.",
    "La calidad de la grabación influye directamente en la precisión del clasificador.",
    "Este mensaje ha sido generado automáticamente para validar el canal de comunicación.",
    "Los algoritmos modernos pueden clonar una voz con apenas unos segundos de muestra.",
    "Es fundamental evaluar el rendimiento del modelo frente a compresión y ruido.",
    "La arquitectura neuronal procesa el espectrograma como si fuera una imagen.",
    "Recuerda guardar todos los cambios en el repositorio antes de cerrar la sesión.",
    "El protocolo de seguridad exige doble factor de autenticación para administradores.",
    "Las pruebas de estrés demuestran cómo cae la precisión en llamadas telefónicas.",
    "Cada muestra de audio se normaliza a dieciséis kilohercios y cuatro segundos.",
    "El detector forense asigna una probabilidad de falsificación a cada fragmento."
]

VOCES_EDGE = [
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
    "es-MX-DaliaNeural",
    "es-MX-JorgeNeural",
]


def normalize_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """Remuestrea a 16kHz, recorta silencios, ajusta a 4s exactos y normaliza volumen."""
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    y, _ = librosa.effects.trim(y, top_db=25)

    if len(y) > TARGET_SAMPLES:
        y = y[:TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        pad_width = TARGET_SAMPLES - len(y)
        y = np.pad(y, (0, pad_width), mode="constant")

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val * 0.95

    return y.astype(np.float32)


def decode_audio_bytes(audio_dict: dict) -> tuple[np.ndarray, int]:
    """Decodifica los bytes crudos (FLAC/OGG/WAV) sin depender de torchcodec."""
    raw_bytes = audio_dict.get("bytes")
    if raw_bytes is not None:
        return sf.read(io.BytesIO(raw_bytes))
    return sf.read(audio_dict["path"])


def build_real_samples(num_samples: int = 20) -> list[dict]:
    print("Descargando 20 muestras reales en streaming (MLS Español)...")
    os.makedirs(f"{SAMPLE_DIR}/real", exist_ok=True)
    ds = load_dataset(
        "facebook/multilingual_librispeech",
        "spanish",
        split="test",
        streaming=True,
    )
    # Evita que Hugging Face intente cargar torchcodec en Windows
    ds = ds.cast_column("audio", Audio(decode=False))

    records = []
    count = 0
    for row in ds:
        audio_data, sr = decode_audio_bytes(row["audio"])

        if len(audio_data) / sr < 2.5:
            continue

        y_norm = normalize_audio(audio_data, sr)
        spk_id = f"real_spk_{row['speaker_id']}"
        filename = f"real_{count:03d}.wav"
        rel_path = f"{SAMPLE_DIR}/real/{filename}"

        sf.write(rel_path, y_norm, TARGET_SR, subtype="PCM_16")

        split = "train" if count < 14 else ("val" if count < 17 else "test")
        records.append({
            "file_path": rel_path,
            "label": 0,
            "speaker_id": spk_id,
            "tts_engine": "none",
            "split": split,
            "condition": "clean",
        })
        count += 1
        if count >= num_samples:
            break

    return records


async def generate_single_edge(text: str, voice: str, temp_mp3: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(temp_mp3)


async def build_fake_samples(num_samples: int = 20) -> list[dict]:
    print("Generando 20 muestras sintéticas (Edge-TTS)...")
    os.makedirs(f"{SAMPLE_DIR}/fake", exist_ok=True)
    records = []

    for i in tqdm(range(num_samples)):
        text = FRASES_SINTETICAS[i % len(FRASES_SINTETICAS)]
        voice = VOCES_EDGE[i % len(VOCES_EDGE)]
        temp_mp3 = f"{SAMPLE_DIR}/fake/temp_{i}.mp3"
        temp_wav = f"{SAMPLE_DIR}/fake/temp_{i}.wav"

        await generate_single_edge(text, voice, temp_mp3)

        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_mp3, "-ar", str(TARGET_SR), "-ac", "1", temp_wav],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        y, sr = sf.read(temp_wav)
        y_norm = normalize_audio(y, sr)

        filename = f"fake_{i:03d}.wav"
        rel_path = f"{SAMPLE_DIR}/fake/{filename}"
        sf.write(rel_path, y_norm, TARGET_SR, subtype="PCM_16")

        os.remove(temp_mp3)
        os.remove(temp_wav)

        split = "train" if i < 14 else ("val" if i < 17 else "test")
        records.append({
            "file_path": rel_path,
            "label": 1,
            "speaker_id": f"fake_{voice}",
            "tts_engine": "edge_tts",
            "split": split,
            "condition": "clean",
        })

    return records


async def main():
    real_records = build_real_samples(20)
    fake_records = await build_fake_samples(20)

    df = pd.DataFrame(real_records + fake_records)
    csv_path = f"{SAMPLE_DIR}/metadata_sample.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nCompletado: {len(df)} muestras guardadas en '{SAMPLE_DIR}' y registradas en '{csv_path}'.")


if __name__ == "__main__":
    asyncio.run(main())