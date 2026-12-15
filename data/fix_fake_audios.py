import asyncio
import glob
import os
import subprocess
import edge_tts
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 16000
TARGET_DURATION = 4.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION)
METADATA_PATH = "data/metadata.csv"
FAKE_DIR = "data/processed/fake_xtts"

# Voces neuronales exclusivas para TRAIN y VAL (sin fuga hacia test)
VOCES_TRAIN_VAL = [
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
    "es-MX-DaliaNeural",
    "es-MX-JorgeNeural",
    "es-CO-GonzaloNeural",
    "es-CO-SalomeNeural",
    "es-CL-CatalinaNeural",
    "es-CL-LorenzoNeural",
    "es-PE-AlexNeural",
    "es-PE-CamilaNeural",
]

# Voces neuronales inéditas exclusivas para TEST (evaluación realista)
VOCES_TEST = [
    "es-AR-ElenaNeural",
    "es-AR-TomasNeural",
    "es-US-AlonsoNeural",
    "es-US-PalomaNeural",
]

TEXTOS_SINTESIS = [
    "La verificación de identidad mediante biometría vocal requiere análisis espectral.",
    "El sistema ha registrado un nuevo inicio de sesión desde un dispositivo desconocido.",
    "Los modelos convolucionales detectan patrones anómalos en las frecuencias altas.",
    "Por motivos de seguridad, necesitamos confirmar los últimos cuatro dígitos de tu cuenta.",
    "La síntesis de voz neuronal ha avanzado enormemente gracias a las arquitecturas modernas.",
    "Mañana revisaremos las métricas de rendimiento sobre el conjunto de validación cruzada.",
    "Nunca compartas códigos de verificación temporal por teléfono ni por mensajería.",
    "El espectrograma muestra la evolución de la energía acústica a lo largo del tiempo.",
    "La compresión de audio en aplicaciones móviles elimina parte de la información de fase.",
    "Estamos entrenando una red neuronal capaz de distinguir grabaciones reales de sintéticas.",
    "El protocolo forense exige evaluar la robustez del clasificador frente a ruido ambiente.",
    "Cada fragmento de audio debe estar normalizado antes de entrar en la red neuronal.",
    "La transferencia internacional quedará autorizada en cuanto confirmes este mensaje de voz.",
    "Los algoritmos de aprendizaje profundo extraen representaciones latentes de la señal.",
    "Es imprescindible separar los locutores entre entrenamiento y prueba para evitar fugas.",
    "El análisis acústico revela pequeñas inconsistencias en la entonación sintética.",
    "Las llamadas telefónicas tradicionales limitan el ancho de banda a ocho kilohercios.",
    "El proyecto combina procesamiento digital de señales con técnicas de ciberseguridad.",
    "Por favor, mantente a la espera mientras comprobamos los datos en nuestro servidor.",
    "La tasa de error equivalente permite comparar distintos detectores de forma objetiva.",
]


def normalize_audio(y: np.ndarray, sr: int) -> np.ndarray:
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    y, _ = librosa.effects.trim(y, top_db=25)

    if len(y) > TARGET_SAMPLES:
        y = y[:TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val * 0.95

    return y.astype(np.float32)


async def synthesize_one(idx: int, row: pd.Series, sem: asyncio.Semaphore) -> dict:
    async with sem:
        out_path = row["file_path"].replace("\\", "/")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        split = row["split"]
        if split in ("train", "val"):
            voice = VOCES_TRAIN_VAL[idx % len(VOCES_TRAIN_VAL)]
        else:
            voice = VOCES_TEST[idx % len(VOCES_TEST)]

        text = TEXTOS_SINTESIS[idx % len(TEXTOS_SINTESIS)]
        temp_mp3 = f"{out_path}.temp.mp3"
        temp_wav = f"{out_path}.temp.wav"

        for intento in range(3):
            try:
                communicate = edge_tts.Communicate(text, voice)
                await communicate.save(temp_mp3)

                subprocess.run(
                    ["ffmpeg", "-y", "-i", temp_mp3, "-ar", str(TARGET_SR), "-ac", "1", temp_wav],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )

                y, sr = sf.read(temp_wav)
                y_norm = normalize_audio(y, sr)
                sf.write(out_path, y_norm, TARGET_SR, subtype="PCM_16")
                break
            except Exception:
                if intento == 2:
                    raise
                await asyncio.sleep(1.5)
            finally:
                if os.path.exists(temp_mp3):
                    os.remove(temp_mp3)
                if os.path.exists(temp_wav):
                    os.remove(temp_wav)

        return {
            "index": row.name,
            "tts_engine": f"edge_tts_{voice.split('-')[1].lower()}",
        }


async def main():
    df = pd.read_csv(METADATA_PATH)

    # 1. Limpiar los archivos corruptos de fake_xtts y degradaciones antiguas
    old_fakes = glob.glob(f"{FAKE_DIR}/*.wav")
    for f in old_fakes:
        os.remove(f)
    print(f"Eliminados {len(old_fakes)} audios corruptos de {FAKE_DIR}.")

    old_degraded = glob.glob("data/processed/test_degraded/**/*.wav", recursive=True)
    for f in old_degraded:
        os.remove(f)
    print(f"Eliminados {len(old_degraded)} audios degradados antiguos para regenerarlos limpios.")

    # 2. Seleccionar todos los registros falsos limpios generados previamente por XTTS
    mask_xtts = (df["label"] == 1) & (df["condition"] == "clean") & (df["file_path"].str.contains("fake_xtts"))
    target_df = df[mask_xtts].copy()
    print(f"Regenerando {len(target_df)} audios falsos nítidos en paralelo (concurrencia=6)...")

    sem = asyncio.Semaphore(6)
    tasks = [synthesize_one(i, row, sem) for i, (_, row) in enumerate(target_df.iterrows())]

    results = []
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Sintetizando voces limpias"):
        res = await coro
        results.append(res)

    for res in results:
        df.at[res["index"], "tts_engine"] = res["tts_engine"]

    df.to_csv(METADATA_PATH, index=False)
    print("\nRegeneración completada. Escucha 2 o 3 archivos en data/processed/fake_xtts/ para verificar.")


if __name__ == "__main__":
    asyncio.run(main())