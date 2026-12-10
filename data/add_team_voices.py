import glob
import os
import re
import subprocess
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

RAW_TEAM_DIR = "data/raw_team"
PROCESSED_DIR = "data/processed"
METADATA_PATH = "data/metadata.csv"

XTTS_LOCAL_DIR = r"C:\Users\santi\.cache\huggingface\hub\models--coqui--XTTS-v2\snapshots\6c2b0d75eae4b7047358e3b6bd9325f857d43f77"

TEXTOS_DEMO = [
    "Verificación de identidad vocal mediante análisis espectral.",
    "Nuevo inicio de sesión desde un dispositivo desconocido.",
    "Confirma los últimos cuatro dígitos de tu cuenta.",
    "La síntesis de voz neuronal avanza cada día más.",
    "Nunca compartas códigos temporales por teléfono.",
    "La transferencia quedará autorizada tras confirmar.",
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


def load_any_audio_with_ffmpeg(in_path: str) -> np.ndarray:
    temp_wav = in_path + ".temp16k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-ar", str(TARGET_SR), "-ac", "1", temp_wav],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    y, sr = sf.read(temp_wav)
    if os.path.exists(temp_wav):
        os.remove(temp_wav)
    return normalize_audio(y, sr)


def main():
    os.makedirs(RAW_TEAM_DIR, exist_ok=True)
    real_dir = f"{PROCESSED_DIR}/real"
    xtts_dir = f"{PROCESSED_DIR}/fake_xtts"
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(xtts_dir, exist_ok=True)

    valid_exts = ("*.wav", "*.m4a", "*.mp3", "*.ogg", "*.opus", "*.aac")
    raw_files = []
    for ext in valid_exts:
        raw_files.extend(glob.glob(f"{RAW_TEAM_DIR}/{ext}"))
    raw_files = sorted(raw_files)

    if not raw_files:
        print(f"No se encontraron audios en '{RAW_TEAM_DIR}/'.")
        print("Guarda ahí archivos como 'santi_01.m4a', 'companero1_01.wav', etc., y vuelve a ejecutar.")
        return

    print(f"[1/2] Normalizando {len(raw_files)} audios reales del equipo...")
    real_records = []
    for idx, fpath in enumerate(raw_files):
        base = os.path.splitext(os.path.basename(fpath))[0]
        # Extrae el nombre antes del primer guion bajo (ej: santi_01 -> santi)
        person = re.split(r"[_\-\d]", base)[0].lower() or f"member{idx}"
        spk_id = f"team_{person}"

        out_real = f"{real_dir}/real_{spk_id}_{idx:02d}.wav"
        y_norm = load_any_audio_with_ffmpeg(fpath)
        sf.write(out_real, y_norm, TARGET_SR, subtype="PCM_16")

        real_records.append({
            "file_path": out_real,
            "label": 0,
            "speaker_id": spk_id,
            "tts_engine": "none",
            "split": "test",
            "condition": "clean",
        })

    print("[2/2] Clonando voces del equipo con XTTS-v2 en GPU...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    speaker_cache = {}
    fake_records = []

    with torch.inference_mode():
        for i, rec in enumerate(tqdm(real_records, desc="Clonando equipo")):
            spk_id = rec["speaker_id"]
            out_fake = f"{xtts_dir}/fake_xtts_{spk_id}_{i:02d}.wav"

            if spk_id not in speaker_cache:
                speaker_cache[spk_id] = xtts_model.get_conditioning_latents(
                    audio_path=[rec["file_path"]]
                )
            gpt_cond_latent, speaker_embedding = speaker_cache[spk_id]

            text = TEXTOS_DEMO[i % len(TEXTOS_DEMO)]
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
            y_norm = normalize_audio(wav_np, 24000)
            sf.write(out_fake, y_norm, TARGET_SR, subtype="PCM_16")

            fake_records.append({
                "file_path": out_fake,
                "label": 1,
                "speaker_id": spk_id,
                "tts_engine": "xtts_v2",
                "split": "test",
                "condition": "clean",
            })

    df_existing = pd.read_csv(METADATA_PATH)
    # Eliminamos entradas previas del equipo si se vuelve a ejecutar
    df_existing = df_existing[~df_existing["speaker_id"].str.startswith("team_")]

    df_final = pd.concat(
        [df_existing, pd.DataFrame(real_records), pd.DataFrame(fake_records)],
        ignore_index=True,
    )
    df_final.to_csv(METADATA_PATH, index=False)
    print(f"\nAñadidas {len(real_records)} muestras reales y {len(fake_records)} clonadas del equipo a {METADATA_PATH}.")
    print("Ejecuta ahora 'data/create_degraded_test.py' para generar también sus versiones degradadas.")


if __name__ == "__main__":
    main()