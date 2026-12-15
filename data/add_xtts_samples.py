"""Replaces selected synthetic clips with local Coqui XTTS-v2 clones."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from TTS.api import TTS
from tqdm import tqdm

from data.create_degraded_test import degrade_noise, degrade_phone, degrade_whatsapp

METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"
REAL_AUDIO_DIR = PROJECT_ROOT / "data" / "processed" / "real"
SAMPLE_RATE = 16_000
TARGET_SAMPLES = 64_000
SEED = 42
SAMPLES_PER_SPLIT = {"train": 160, "val": 32, "test": 32}
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEGRADED_CONDITIONS = ("whatsapp", "phone", "noise")

TEXTS = (
    "La verificación de identidad vocal requiere analizar cuidadosamente cada señal.",
    "El sistema detectó un patrón inusual durante la llamada de esta mañana.",
    "Por favor, confirma los últimos cuatro dígitos de tu cuenta bancaria.",
    "La síntesis de voz neuronal continúa avanzando con nuevas técnicas.",
    "Revisaremos los resultados de la evaluación al finalizar el experimento.",
    "Nunca compartas tus códigos de seguridad con personas desconocidas.",
    "El espectrograma permite observar la energía de las frecuencias.",
    "Cada fragmento de audio se procesa con una frecuencia de dieciséis kilohercios.",
    "Las redes profundas aprenden características importantes de la señal.",
    "La llamada telefónica puede reducir el ancho de banda disponible.",
    "El análisis forense compara voces auténticas con voces generadas.",
    "Asegúrate de guardar una copia de los resultados antes de continuar.",
    "La prueba final se realizará con locutores que no aparecen en entrenamiento.",
    "Un detector robusto debe reconocer distintas formas de voz sintética.",
    "El equipo revisará las métricas después de completar cada modelo.",
    "La grabación debe mantenerse limpia para facilitar el análisis acústico.",
    "El resultado depende de la calidad del audio de referencia utilizado.",
    "En este ejemplo hablaremos con claridad y mantendremos un ritmo natural.",
    "La investigación estudia cómo identificar audio manipulado digitalmente.",
    "El informe resume los cambios realizados en el conjunto de datos.",
)


def _patch_xtts_transformer() -> None:
    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
    import TTS.tts.layers.xtts.gpt_inference as gpt_inference

    def clean_forward(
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

        sequence_length = past_key_values.get_seq_length()
        if sequence_length == 0:
            token_embeddings = self.transformer.wte(input_ids)
            inputs_embeds = torch.cat([self.cached_prefix_emb, token_embeddings], dim=1)
            position_ids = torch.arange(
                inputs_embeds.shape[1], dtype=torch.long, device=inputs_embeds.device
            ).unsqueeze(0)
            input_ids = None
        else:
            prefix_length = self.cached_prefix_emb.shape[1]
            position = max(0, sequence_length - prefix_length)
            position_ids = torch.tensor([[position]], dtype=torch.long, device=input_ids.device)
            inputs_embeds = None

        outputs = self.transformer(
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
        return CausalLMOutputWithCrossAttentions(
            loss=None,
            logits=self.lm_head(outputs.last_hidden_state),
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    gpt_inference.GPT2InferenceModel.forward = clean_forward


def _local_model_dir() -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--coqui--XTTS-v2" / "snapshots"
    snapshots = sorted(path for path in cache.glob("*") if (path / "config.json").is_file())
    if not snapshots:
        raise FileNotFoundError(f"No hay un snapshot local de XTTS-v2 en {cache}")
    return snapshots[-1]


def _load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("XTTS-v2 requiere CUDA; no se continuará en CPU.")
    model_dir = _local_model_dir()
    _patch_xtts_transformer()
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    print(f"Cargando {MODEL_NAME} desde el snapshot local {model_dir} en CUDA...")
    return TTS(model_path=str(model_dir), config_path=str(model_dir / "config.json")).to("cuda")


def _normalise_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

    audio, _ = librosa.effects.trim(audio, top_db=25)
    if audio.size > TARGET_SAMPLES:
        audio = audio[:TARGET_SAMPLES]
    elif audio.size < TARGET_SAMPLES:
        audio = np.pad(audio, (0, TARGET_SAMPLES - audio.size))

    peak = np.max(np.abs(audio), initial=0.0)
    if peak > 0:
        audio = audio * (0.95 / peak)
    return audio.astype(np.float32)


def _prepare_selection(metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, Path]]:
    required = {"file_path", "label", "speaker_id", "tts_engine", "condition", "split"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Faltan columnas en metadata.csv: {sorted(missing)}")
    if len(metadata) != 2022 or metadata["label"].value_counts().to_dict() != {0: 1011, 1: 1011}:
        raise ValueError("metadata.csv debe conservar las 2.022 filas y el balance 1.011/1.011.")

    clean_real = metadata[
        (metadata["label"] == 0)
        & (metadata["condition"] == "clean")
        & metadata["file_path"].astype(str).str.startswith("data/processed/real/")
    ].copy()
    clean_real["_speaker_key"] = clean_real["speaker_id"].astype(str).str.strip()
    speaker_splits = clean_real.groupby("_speaker_key")["split"].nunique()
    if (speaker_splits > 1).any():
        raise ValueError("Se detectó fuga de locutores reales entre splits.")

    references: Dict[Tuple[str, str], Path] = {}
    for _, row in clean_real.sort_values("file_path").iterrows():
        key = (str(row["split"]), str(row["_speaker_key"]))
        reference = PROJECT_ROOT / str(row["file_path"])
        if not reference.is_file():
            raise FileNotFoundError(f"No existe el audio real de referencia: {reference}")
        references.setdefault(key, reference)

    selected_parts = []
    reference_by_index: Dict[int, Path] = {}
    for split, count in SAMPLES_PER_SPLIT.items():
        candidates = metadata[
            (metadata["label"] == 1)
            & (metadata["split"] == split)
            & (metadata["condition"] == "clean")
        ].copy()
        candidates["_speaker_key"] = candidates["speaker_id"].astype(str).str.strip()
        candidates = candidates[
            candidates["_speaker_key"].map(lambda speaker: (split, speaker) in references)
        ]
        if candidates["file_path"].duplicated().any():
            raise ValueError(f"Hay rutas sintéticas duplicadas en el split {split}.")
        if len(candidates) < count:
            raise ValueError(f"Solo hay {len(candidates)} fakes con referencia real en {split}; se requieren {count}.")

        selected = candidates.sample(n=count, random_state=SEED).sort_index()
        for index, row in selected.iterrows():
            speaker_key = str(row["_speaker_key"])
            reference_by_index[index] = references[(split, speaker_key)]
            reference_speaker = clean_real[
                (clean_real["split"] == split) & (clean_real["_speaker_key"] == speaker_key)
            ]["speaker_id"].iloc[0]
            metadata.at[index, "speaker_id"] = reference_speaker
        selected_parts.append(selected.drop(columns="_speaker_key"))

    selected_rows = pd.concat(selected_parts).sort_index()
    return selected_rows, reference_by_index


def _synthesise(model, reference: Path, text: str, output_path: Path, latent_cache: dict) -> None:
    speaker_key = str(reference)
    if speaker_key not in latent_cache:
        latent_cache[speaker_key] = model.synthesizer.tts_model.get_conditioning_latents(
            audio_path=[str(reference)]
        )
    conditioning, embedding = latent_cache[speaker_key]
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        result = model.synthesizer.tts_model.inference(
            text=text,
            language="es",
            gpt_cond_latent=conditioning,
            speaker_embedding=embedding,
            temperature=0.7,
            enable_text_splitting=False,
            max_new_tokens=112,
        )
    audio = _normalise_audio(np.asarray(result["wav"], dtype=np.float32), 24_000)
    sf.write(output_path, audio, SAMPLE_RATE, subtype="PCM_16")


def _stage_degraded_audio(clean_path: Path, condition: str, output_path: Path, rng) -> None:
    if condition == "whatsapp":
        degrade_whatsapp(str(clean_path), str(output_path))
    elif condition == "phone":
        degrade_phone(str(clean_path), str(output_path))
    elif condition == "noise":
        degrade_noise(str(clean_path), str(output_path), rng, snr_db=15.0)
    else:
        raise ValueError(f"Condición degradada desconocida: {condition}")


def main() -> None:
    metadata = pd.read_csv(METADATA_PATH)
    selected, reference_by_index = _prepare_selection(metadata)

    if not metadata["file_path"].is_unique:
        raise ValueError("metadata.csv contiene rutas duplicadas; no se pueden reemplazar sin ambigüedad.")

    stage_pairs: List[Tuple[Path, Path]] = []
    selected_indices = set(selected.index)
    degraded_indices = set()
    degraded_by_clean: Dict[int, Dict[str, int]] = {}
    stage_root_parent = PROJECT_ROOT / "data" / "processed"
    model = _load_model()

    with tempfile.TemporaryDirectory(prefix="xtts_stage_", dir=stage_root_parent) as temporary_dir:
        stage_root = Path(temporary_dir)
        clean_stage_dir = stage_root / "clean"
        degraded_stage_dir = stage_root / "degraded"
        clean_stage_dir.mkdir()
        degraded_stage_dir.mkdir()
        latent_cache = {}
        output_index = 0

        for index, row in tqdm(selected.iterrows(), total=len(selected), desc="Generando clips XTTS-v2"):
            target = PROJECT_ROOT / str(row["file_path"])
            if not target.is_file():
                raise FileNotFoundError(f"No existe el WAV que se va a reemplazar: {target}")
            staged_clean = clean_stage_dir / f"{output_index:03d}.wav"
            _synthesise(
                model,
                reference_by_index[index],
                TEXTS[output_index % len(TEXTS)],
                staged_clean,
                latent_cache,
            )
            stage_pairs.append((staged_clean, target))
            metadata.at[index, "tts_engine"] = "xtts_v2"
            output_index += 1

            if row["split"] == "test":
                degraded_by_clean[index] = {}
                clean_stem = Path(str(row["file_path"])).stem
                for condition in DEGRADED_CONDITIONS:
                    relative_path = (
                        Path("data")
                        / "processed"
                        / "test_degraded"
                        / condition
                        / f"{clean_stem}_{condition}.wav"
                    )
                    matches = metadata.index[metadata["file_path"] == relative_path.as_posix()]
                    if len(matches) == 0:
                        continue
                    if len(matches) != 1:
                        raise ValueError(f"Hay varias copias degradadas para {relative_path}.")
                    degraded_index = int(matches[0])
                    degraded_target = PROJECT_ROOT / relative_path
                    if not degraded_target.is_file():
                        raise FileNotFoundError(f"Falta la copia degradada registrada: {degraded_target}")
                    staged_degraded = degraded_stage_dir / f"{output_index:03d}_{condition}.wav"
                    _stage_degraded_audio(
                        staged_clean,
                        condition,
                        staged_degraded,
                        np.random.default_rng(SEED + output_index),
                    )
                    stage_pairs.append((staged_degraded, degraded_target))
                    degraded_indices.add(degraded_index)
                    degraded_by_clean[index][condition] = degraded_index
                    metadata.at[degraded_index, "speaker_id"] = metadata.at[index, "speaker_id"]
                    metadata.at[degraded_index, "tts_engine"] = "xtts_v2"

        del model
        torch.cuda.empty_cache()

        for index, condition_rows in degraded_by_clean.items():
            for condition, degraded_index in condition_rows.items():
                if metadata.at[degraded_index, "tts_engine"] != "xtts_v2":
                    raise AssertionError(f"Motor TTS inconsistente en {condition} para el índice {index}.")

        if len(selected_indices) != 224:
            raise AssertionError(f"Se seleccionaron {len(selected_indices)} clips; se esperaban 224.")
        final_counts = metadata["label"].value_counts().to_dict()
        if len(metadata) != 2022 or final_counts != {0: 1011, 1: 1011}:
            raise AssertionError("El cambio alteraría el número de filas o el balance de clases.")
        metadata_stage = stage_root / "metadata.csv"
        metadata.to_csv(metadata_stage, index=False)
        metadata_backup = stage_root / "metadata.original.csv"
        shutil.copy2(METADATA_PATH, metadata_backup)

        backup_dir = stage_root / "backups"
        backup_dir.mkdir()
        replaced: List[Tuple[Path, Path]] = []
        try:
            for number, (staged, target) in enumerate(stage_pairs):
                backup = backup_dir / f"{number:04d}.wav"
                shutil.copy2(target, backup)
                os.replace(staged, target)
                replaced.append((backup, target))
            os.replace(metadata_stage, METADATA_PATH)
        except Exception:
            for backup, target in reversed(replaced):
                os.replace(backup, target)
            if not metadata_backup.exists():
                raise
            shutil.copy2(metadata_backup, METADATA_PATH)
            raise

    print(
        f"XTTS-v2 actualizado: {len(selected_indices)} clips limpios "
        f"(train=160, val=32, test=32) y {len(degraded_indices)} copias degradadas. "
        "metadata.csv permanece en 2.022 filas (1.011 reales / 1.011 fakes)."
    )


if __name__ == "__main__":
    main()
