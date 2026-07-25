"""Activation artifact serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .util import sha256_file, write_json


def safe_model_name(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "_")


def save_activation_artifact(
    output_dir: Path,
    model_id: str,
    split: str,
    activations: np.ndarray,
    examples: pd.DataFrame,
    metadata: dict[str, object],
) -> Path:
    model_dir = output_dir / safe_model_name(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    activation_path = model_dir / f"{split}_activations.npz"
    activations = np.asarray(activations, dtype=np.float32)
    if not np.isfinite(activations).all():
        raise ValueError("Refusing to serialize non-finite activations.")
    np.savez_compressed(
        activation_path,
        activations=activations,
        labels=examples["emotion"].to_numpy(dtype=str),
        example_ids=examples["example_id"].to_numpy(dtype=str),
    )
    manifest = {
        **metadata,
        "model_id": model_id,
        "split": split,
        "examples": len(examples),
        "activation_shape": list(activations.shape),
        "activation_storage_dtype": str(activations.dtype),
        "artifact": {
            "path": str(activation_path),
            "sha256": sha256_file(activation_path),
        },
    }
    write_json(model_dir / f"{split}_manifest.json", manifest)
    return activation_path


def load_activation_artifact(
    output_dir: Path,
    model_id: str,
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = output_dir / safe_model_name(model_id) / f"{split}_activations.npz"
    with np.load(path) as payload:
        return (
            payload["activations"].astype(np.float32),
            payload["labels"].astype(str),
            payload["example_ids"].astype(str),
        )


def write_probe_results(
    output_dir: Path,
    model_id: str,
    layers: list[object],
    summary: dict[str, object],
) -> None:
    model_dir = output_dir / safe_model_name(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = [vars(item) for item in layers]
    pd.DataFrame(rows).to_csv(model_dir / "layer_probe_results.csv", index=False)
    write_json(model_dir / "probe_summary.json", summary)
