import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np
import torch

SAMPLE_RATE = 16_000
CLIP_SECONDS = 4
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 40


def load_fixed_audio(
    wav_path: Union[str, Path],
    sample_rate: int = SAMPLE_RATE,
    clip_seconds: int = CLIP_SECONDS,
) -> np.ndarray:
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de audio: {path}")

    target_samples = sample_rate * clip_seconds
    audio, _ = librosa.load(
        str(path),
        sr=sample_rate,
        mono=True,
        duration=clip_seconds,
    )
    if audio.size > target_samples:
        audio = audio[:target_samples]
    elif audio.size < target_samples:
        audio = np.pad(audio, (0, target_samples - audio.size))
    return audio


def wav_to_logmel_tensor(
    wav_path: Union[str, Path],
    sample_rate: int = SAMPLE_RATE,
    clip_seconds: int = CLIP_SECONDS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
) -> torch.Tensor:
    audio = load_fixed_audio(wav_path, sample_rate=sample_rate, clip_seconds=clip_seconds)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)  # (1, 128, 126)


def extract_mfcc_and_logmel(
    wav_path: Union[str, Path],
) -> Tuple[np.ndarray, torch.Tensor]:
    audio = load_fixed_audio(wav_path)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    mfcc_mean = mfcc.mean(axis=1).astype(np.float32)

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    mel_tensor = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)
    return mfcc_mean, mel_tensor