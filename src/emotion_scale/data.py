"""Privacy-minimized dataset preparation."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .constants import EMOTIONS, ENVENT_LABEL_MAP, EXACT_EMOTION_FORMS, SEED
from .util import sha256_file, write_json

_WHITESPACE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return _WHITESPACE.sub(" ", value).strip()


def contains_exact_emotion_form(text: str, emotion: str) -> bool:
    forms = "|".join(re.escape(form) for form in EXACT_EMOTION_FORMS[emotion])
    return re.search(rf"\b(?:{forms})\b", text, flags=re.IGNORECASE) is not None


def prepare_envent_frame(
    csv_path: Path,
    split: str,
    rounds: tuple[str, ...],
    max_per_emotion: int | None = None,
) -> pd.DataFrame:
    usecols = ["round_number", "text_id", "emotion", "generated_text"]
    # The upstream release contains Windows-1252 punctuation bytes.
    frame = pd.read_csv(csv_path, usecols=usecols, encoding="cp1252")
    frame = frame[frame["round_number"].isin(rounds)].copy()
    frame["emotion"] = frame["emotion"].map(ENVENT_LABEL_MAP)
    frame["text"] = frame["generated_text"].map(normalize_text)
    frame = frame.dropna(subset=["emotion"])
    frame = frame[frame["emotion"].isin(EMOTIONS)]
    frame = frame[frame["text"].str.split().str.len() >= 4]
    frame = frame.drop_duplicates(subset=["text"])
    frame["keyword_free"] = [
        not contains_exact_emotion_form(text, emotion)
        for text, emotion in zip(frame["text"], frame["emotion"], strict=True)
    ]
    frame = frame[frame["keyword_free"]].copy()
    frame["source_split"] = split
    frame["example_id"] = [f"{split}:{value}" for value in frame["text_id"].astype(str)]
    frame = frame[["example_id", "source_split", "emotion", "text", "keyword_free"]]

    if max_per_emotion is not None:
        sample_size = min(max_per_emotion, frame.groupby("emotion").size().min())
        frame = (
            frame.groupby("emotion", group_keys=False)
            .sample(n=sample_size, random_state=SEED)
            .reset_index(drop=True)
        )
    else:
        frame = frame.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return frame


def write_envent_manifests(
    source_csv: Path,
    output_dir: Path,
    max_per_emotion: int | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rounds = ("round-2", "round-3", "round-4", "round-5")
    validation_rounds = ("round-6",)
    train = prepare_envent_frame(
        source_csv,
        "train",
        rounds=train_rounds,
        max_per_emotion=max_per_emotion,
    )
    validation = prepare_envent_frame(
        source_csv,
        "validation",
        rounds=validation_rounds,
        max_per_emotion=max_per_emotion,
    )
    validation = validation[~validation["text"].isin(set(train["text"]))].reset_index(drop=True)

    train_path = output_dir / "envent_train.jsonl"
    validation_path = output_dir / "envent_validation.jsonl"
    train.to_json(train_path, orient="records", lines=True, force_ascii=False)
    validation.to_json(validation_path, orient="records", lines=True, force_ascii=False)

    manifest = {
        "inputs": {
            "source": {"path": str(source_csv), "sha256": sha256_file(source_csv)},
        },
        "split_definition": {
            "train_rounds": list(train_rounds),
            "validation_rounds": list(validation_rounds),
            "excluded_rounds": ["round-7", "round-8", "round-9"],
        },
        "outputs": {
            "train": {"path": str(train_path), "sha256": sha256_file(train_path)},
            "validation": {
                "path": str(validation_path),
                "sha256": sha256_file(validation_path),
            },
        },
        "counts": {
            "train": train["emotion"].value_counts().sort_index().to_dict(),
            "validation": validation["emotion"].value_counts().sort_index().to_dict(),
        },
        "retained_columns": list(train.columns),
        "excluded_upstream_columns": (
            "all columns except round_number, text_id, emotion, generated_text"
        ),
        "max_per_emotion": max_per_emotion,
    }
    write_json(output_dir / "envent_manifest.json", manifest)
    return manifest


def load_prepared_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / f"envent_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared split not found at {path}. Run `emotion-scale prepare-envent` first."
        )
    return pd.read_json(path, lines=True)
