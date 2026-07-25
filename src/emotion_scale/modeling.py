"""Model loading and last-token activation extraction."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import emotion_classification_messages


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    revision: str | None


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(
    model_id: str,
    device_name: str = "auto",
    dtype_name: str = "float32",
) -> LoadedModel:
    device = select_device(device_name)
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    # The published Qwen generation config contains sampling-only defaults.
    # They have no effect under greedy decoding but Transformers warns about
    # them on every call unless they are explicitly cleared.
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        revision=getattr(model.config, "_commit_hash", None),
    )


@torch.inference_mode()
def extract_last_token_hidden_states(
    loaded: LoadedModel,
    texts: list[str],
    batch_size: int = 4,
) -> tuple[np.ndarray, list[str]]:
    model = loaded.model
    tokenizer = loaded.tokenizer
    batches: list[np.ndarray] = []
    prompts: list[str] = []

    for start in tqdm(range(0, len(texts), batch_size), desc="extracting activations"):
        batch_texts = texts[start : start + batch_size]
        batch_prompts = [
            tokenizer.apply_chat_template(
                emotion_classification_messages(text),
                tokenize=False,
                add_generation_prompt=True,
            )
            for text in batch_texts
        ]
        inputs = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(loaded.device)
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)

        # Padding can place the final real token at different positions.
        final_positions = inputs["attention_mask"].sum(dim=1) - 1
        layer_arrays = []
        for hidden in outputs.hidden_states:
            batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
            selected = hidden[batch_indices, final_positions]
            layer_arrays.append(selected.float().cpu())
        stacked = torch.stack(layer_arrays, dim=1)
        array = stacked.numpy()
        if not np.isfinite(array).all():
            bad_layers = np.flatnonzero(~np.isfinite(array).all(axis=(0, 2))).tolist()
            raise ValueError(f"Non-finite model activations at layers {bad_layers}.")
        batches.append(array)
        prompts.extend(batch_prompts)
        del outputs, inputs, stacked

    return np.concatenate(batches, axis=0), prompts


def release_model(loaded: LoadedModel) -> None:
    loaded.model = None
    loaded.tokenizer = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
