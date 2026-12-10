import asyncio
import glob
import io
import os
import random
import re
import subprocess
import edge_tts
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from TTS.api import TTS

TARGET_SR = 16000
TARGET_DURATION = 4.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION)
PROCESSED_DIR = "data/processed"

XTTS_LOCAL_DIR = r"C:\Users\santi\.cache\huggingface\hub\models--coqui--XTTS-v2\snapshots\6c2b0d75eae4b7047358e3b6bd9325f857d43f77"

# 600 reales + 600 falsos = 1.200 clips (~25-30 min en RTX 3050 con FP16 y caché de locutor)
NUM_REAL_CLIPS = 600
SEED = 42

# Frases calibradas a ~3.5 - 4.2 segundos para no desperdiciar cómputo autorregresivo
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

VOCES_CROSS_TTS = [
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
    "es-MX-DaliaNeural",
    "es-MX-JorgeNeural",
    "es-AR-ElenaNeural",
    "es-AR-TomasNeural",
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


def decode_audio_bytes(audio_dict: dict) -> tuple[np.ndarray, int]:
    raw_bytes = audio_dict.get("bytes")
    if raw_bytes is not None:
        return sf.read(io.BytesIO(raw_bytes))
    return sf.read(audio_dict["path"])


def assign_speaker_splits(df: pd.DataFrame) -> pd.DataFrame:
    unique_speakers = sorted(df["speaker_id"].unique().tolist())
    random.seed(SEED)
    random.shuffle(unique_speakers)

    n_spk = len(unique_speakers)
    train_spks = set(unique_speakers[: int(0.70 * n_spk)])
    val_spks = set(unique_speakers[int(0.70 * n_spk) : int(0.85 * n_spk)])

    def get_split(spk):
        if spk in train_spks:
            return "train"
        elif spk in val_spks:
            return "val"
        return "test"

    df["split"] = df["speaker_id"].apply(get_split)
    return df


def collect_or_load_real_audios(num_clips: int) -> pd.DataFrame:
    real_dir = f"{PROCESSED_DIR}/real"
    os.makedirs(real_dir, exist_ok=True)
    existing_files = sorted(glob.glob(f"{real_dir}/real_spk*.wav"))

    if len(existing_files) >= num_clips:
        print(f"[1/3] Detectados {len(existing_files)} audios reales en disco. Usando {num_clips}...")
        records = []
        for path in existing_files[:num_clips]:
            norm_path = path.replace("\\", "/")
            match = re.search(r"real_spk(\d+)_", norm_path)
            spk = match.group(1) if match else "unknown"
            records.append({
                "file_path": norm_path,
                "label": 0,
                "speaker_id": f"spk_{spk}",
                "tts_engine": "none",
                "condition": "clean",
            })
        return assign_speaker_splits(pd.DataFrame(records))

    print(f"[1/3] Recopilando {num_clips} audios reales de MLS Español...")
    from datasets import Audio, load_dataset

    ds = load_dataset(
        "facebook/multilingual_librispeech",
        "spanish",
        split="train",
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    raw_items = []
    speaker_counts = {}
    MAX_PER_SPEAKER = 40

    pbar = tqdm(total=num_clips, desc="Audios reales")
    for row in ds:
        spk = str(row["speaker_id"])
        if speaker_counts.get(spk, 0) >= MAX_PER_SPEAKER:
            continue

        audio_data, sr = decode_audio_bytes(row["audio"])
        if len(audio_data) / sr < 3.0:
            continue

        y_norm = normalize_audio(audio_data, sr)
        idx = len(raw_items)
        rel_path = f"{real_dir}/real_spk{spk}_{idx:04d}.wav"
        sf.write(rel_path, y_norm, TARGET_SR, subtype="PCM_16")

        raw_items.append({
            "file_path": rel_path,
            "label": 0,
            "speaker_id": f"spk_{spk}",
            "tts_engine": "none",
            "condition": "clean",
        })
        speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
        pbar.update(1)

        if len(raw_items) >= num_clips:
            break
    pbar.close()

    return assign_speaker_splits(pd.DataFrame(raw_items))


def generate_xtts_clones(df_real: pd.DataFrame) -> list[dict]:
    print("[2/3] Cargando XTTS-v2 en GPU con aceleración FP16 y caché por locutor...")
    xtts_dir = f"{PROCESSED_DIR}/fake_xtts"
    os.makedirs(xtts_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo activo: {device}")
    os.environ["COQUI_TOS_AGREED"] = "1"

    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
    import TTS.tts.layers.xtts.gpt_inference as gpt_inf

    def _clean_xtts_forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        if past_key_values is None:
            past_key_values = DynamicCache()
        elif isinstance(past_key_values, tuple):
            past_key_values = DynamicCache.from_legacy_cache(past_key_values)

        seq_len = past_key_values.get_seq_length()
        if seq_len == 0:
            token_emb = self.transformer.wte(input_ids)
            inputs_embeds = torch.cat([self.cached_prefix_emb, token_emb], dim=1)
            position_ids = torch.arange(
                0, inputs_embeds.shape[1], dtype=torch.long, device=inputs_embeds.device
            ).unsqueeze(0)
            input_ids = None
        else:
            prefix_len = self.cached_prefix_emb.shape[1]
            pos = max(0, seq_len - prefix_len)
            position_ids = torch.tensor([[pos]], dtype=torch.long, device=input_ids.device)
            inputs_embeds = None

        transformer_outputs = self.transformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=None,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)

        return CausalLMOutputWithCrossAttentions(
            loss=None,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )

    gpt_inf.GPT2InferenceModel.forward = _clean_xtts_forward

    tts = TTS(
        model_path=XTTS_LOCAL_DIR,
        config_path=os.path.join(XTTS_LOCAL_DIR, "config.json"),
    ).to(device)

    xtts_model = tts.synthesizer.tts_model
    xtts_model.gpt.gpt_inference.config._attn_implementation = "eager"
    xtts_model.gpt.gpt.config._attn_implementation = "eager"
    xtts_model.eval()

    # Precalculamos el embedding de voz UNA sola vez por locutor (ahorra ~50% de tiempo)
    speaker_latents_cache = {}

    records = []
    train_val_df = df_real[df_real["split"].isin(["train", "val"])]
    test_df = df_real[df_real["split"] == "test"]
    test_xtts_df = test_df.iloc[: len(test_df) // 2]

    target_df = pd.concat([train_val_df, test_xtts_df], ignore_index=True)

    with torch.inference_mode():
        for i, row in tqdm(target_df.iterrows(), total=len(target_df), desc="Clonando con XTTS-v2"):
            spk_id = row["speaker_id"]
            out_path = f"{xtts_dir}/fake_xtts_{spk_id}_{i:04d}.wav"

            if not os.path.exists(out_path):
                if spk_id not in speaker_latents_cache:
                    gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
                        audio_path=[row["file_path"]]
                    )
                    speaker_latents_cache[spk_id] = (gpt_cond_latent, speaker_embedding)
                else:
                    gpt_cond_latent, speaker_embedding = speaker_latents_cache[spk_id]

                text = TEXTOS_CLONACION[i % len(TEXTOS_CLONACION)]

                # Inferencia directa en memoria con FP16 Tensor Cores (sin escribir temp.wav)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    out = xtts_model.inference(
                        text=text,
                        language="es",
                        gpt_cond_latent=gpt_cond_latent,
                        speaker_embedding=speaker_embedding,
                        temperature=0.7,
                        enable_text_splitting=False,
                    )

                wav_np = np.array(out["wav"], dtype=np.float32)
                # XTTS genera nativamente a 24.000 Hz
                y_norm = normalize_audio(wav_np, 24000)
                sf.write(out_path, y_norm, TARGET_SR, subtype="PCM_16")

            records.append({
                "file_path": out_path,
                "label": 1,
                "speaker_id": spk_id,
                "tts_engine": "xtts_v2",
                "split": row["split"],
                "condition": "clean",
            })

    return records


async def generate_cross_tts_test(num_samples: int) -> list[dict]:
    print(f"[3/3] Generando {num_samples} muestras Cross-TTS para el test set...")
    cross_dir = f"{PROCESSED_DIR}/fake_cross_tts"
    os.makedirs(cross_dir, exist_ok=True)
    records = []

    for i in tqdm(range(num_samples), desc="Cross-TTS (Edge)"):
        out_path = f"{cross_dir}/fake_cross_{i:04d}.wav"
        voice = VOCES_CROSS_TTS[i % len(VOCES_CROSS_TTS)]

        if not os.path.exists(out_path):
            text = TEXTOS_CLONACION[(i + 7) % len(TEXTOS_CLONACION)]
            temp_mp3 = f"{cross_dir}/temp_{i}.mp3"
            temp_wav = f"{cross_dir}/temp_{i}.wav"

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

            os.remove(temp_mp3)
            os.remove(temp_wav)

        records.append({
            "file_path": out_path,
            "label": 1,
            "speaker_id": f"cross_{voice}",
            "tts_engine": "edge_tts",
            "split": "test",
            "condition": "clean",
        })

    return records


async def main():
    df_real = collect_or_load_real_audios(NUM_REAL_CLIPS)
    xtts_records = generate_xtts_clones(df_real)

    num_test_real = len(df_real[df_real["split"] == "test"])
    num_cross = num_test_real - (num_test_real // 2)
    cross_records = await generate_cross_tts_test(num_cross)

    df_full = pd.concat(
        [df_real, pd.DataFrame(xtts_records), pd.DataFrame(cross_records)],
        ignore_index=True,
    )
    df_full.to_csv("data/metadata.csv", index=False)

    print("\n--- RESUMEN DEL DATASET GENERADO ---")
    print(df_full.groupby(["split", "label", "tts_engine"]).size())


if __name__ == "__main__":
    asyncio.run(main())