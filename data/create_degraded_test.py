import os
import subprocess
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 16000
TARGET_SAMPLES = TARGET_SR * 4
METADATA_PATH = "data/metadata.csv"
DEGRADED_DIR = "data/processed/test_degraded"
SEED = 42

try:  # ffmpeg estático: evita choques de DLL con el ffmpeg de conda en Windows
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


def ensure_length_and_norm(y: np.ndarray) -> np.ndarray:
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if len(y) > TARGET_SAMPLES:
        y = y[:TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val * 0.95
    return y.astype(np.float32)


def degrade_whatsapp(in_path: str, out_path: str) -> None:
    temp_ogg = out_path + ".temp.ogg"
    subprocess.run(
        [
            FFMPEG, "-y", "-i", in_path,
            "-c:a", "libopus", "-b:a", "16k", "-ar", "16000", "-ac", "1",
            temp_ogg,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        [
            FFMPEG, "-y", "-i", temp_ogg,
            "-ar", str(TARGET_SR), "-ac", "1",
            out_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    if os.path.exists(temp_ogg):
        os.remove(temp_ogg)

    y, _ = sf.read(out_path)
    sf.write(out_path, ensure_length_and_norm(y), TARGET_SR, subtype="PCM_16")


def degrade_phone(in_path: str, out_path: str) -> None:
    # Filtro paso banda telefónico (300-3400 Hz) + submuestreo a 8 kHz
    subprocess.run(
        [
            FFMPEG, "-y", "-i", in_path,
            "-af", "highpass=f=300,lowpass=f=3400",
            "-ar", "8000", "-ac", "1",
            out_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    y, sr = sf.read(out_path)
    y_16k = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    sf.write(out_path, ensure_length_and_norm(y_16k), TARGET_SR, subtype="PCM_16")


def degrade_noise(in_path: str, out_path: str, rng: np.random.Generator, snr_db: float = 15.0) -> None:
    y, _ = sf.read(in_path)
    sig_power = np.mean(y ** 2)
    if sig_power > 0:
        noise_power = sig_power / (10 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape)
        y_noisy = y + noise
    else:
        y_noisy = y

    sf.write(out_path, ensure_length_and_norm(y_noisy), TARGET_SR, subtype="PCM_16")


def main():
    os.makedirs(DEGRADED_DIR, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)

    # Tomamos solo las filas limpias del conjunto de test
    clean_test_df = df[(df["split"] == "test") & (df["condition"] == "clean")].copy()
    print(f"Audios limpios de test encontrados: {len(clean_test_df)}")

    rng = np.random.default_rng(SEED)
    new_records = []

    conditions = ["whatsapp", "phone", "noise"]

    for cond in conditions:
        cond_dir = f"{DEGRADED_DIR}/{cond}"
        os.makedirs(cond_dir, exist_ok=True)

        for _, row in tqdm(clean_test_df.iterrows(), total=len(clean_test_df), desc=f"Degradando ({cond})"):
            in_path = row["file_path"]
            base_name = os.path.basename(in_path).replace(".wav", f"_{cond}.wav")
            out_path = f"{cond_dir}/{base_name}"

            if not os.path.exists(out_path):
                if cond == "whatsapp":
                    degrade_whatsapp(in_path, out_path)
                elif cond == "phone":
                    degrade_phone(in_path, out_path)
                elif cond == "noise":
                    degrade_noise(in_path, out_path, rng, snr_db=15.0)

            new_records.append({
                "file_path": out_path,
                "label": row["label"],
                "speaker_id": row["speaker_id"],
                "tts_engine": row["tts_engine"],
                "split": "test",
                "condition": cond,
            })

    # Reemplazamos degradaciones previas de test para evitar duplicados al re-ejecutar
    df_base = df[~((df["split"] == "test") & (df["condition"].isin(conditions)))]
    df_updated = pd.concat([df_base, pd.DataFrame(new_records)], ignore_index=True)
    df_updated.to_csv(METADATA_PATH, index=False)

    print("\n--- RESUMEN ACTUALIZADO DE METADATA.CSV ---")
    print(df_updated.groupby(["split", "condition", "label"]).size())


if __name__ == "__main__":
    main()