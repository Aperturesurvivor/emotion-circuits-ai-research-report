"""Lexical-cue and shuffled-label robustness checks for representation probes."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .artifacts import load_activation_artifact, safe_model_name, write_probe_results
from .constants import EMOTIONS, SEED
from .probing import evaluate_layers, make_probe
from .util import write_json

BROAD_CUES = {
    "anger": (
        "anger angry angrily fury furious enraged rage annoyed irritation "
        "irritated irate mad outrage"
    ),
    "disgust": (
        "disgust disgusted disgusting revulsion revolted revolting repulsed "
        "repulsive sickened gross"
    ),
    "fear": (
        "fear feared fearful afraid scared frightened terrifying terrified "
        "anxious worried panic panicked"
    ),
    "happiness": (
        "happy happiness happily joy joyful delighted pleased thrilled glad excited elated"
    ),
    "sadness": (
        "sad sadness sadly sorrow sorrowful grief grieving unhappy depressed "
        "heartbroken miserable"
    ),
    "surprise": (
        "surprise surprised surprising astonished amazed shocked unexpected startled"
    ),
}


def broad_cue_free(text: str, emotion: str) -> bool:
    forms = "|".join(re.escape(form) for form in BROAD_CUES[emotion].split())
    return re.search(rf"\b(?:{forms})\b", text, flags=re.IGNORECASE) is None


def run_probe_robustness(
    model_id: str,
    activation_dir: Path,
    data_dir: Path,
    result_dir: Path,
) -> dict[str, object]:
    train_x, train_y, train_ids = load_activation_artifact(
        activation_dir, model_id, "train"
    )
    validation_x, validation_y, validation_ids = load_activation_artifact(
        activation_dir, model_id, "validation"
    )
    train_frame = (
        pd.read_json(data_dir / "envent_train.jsonl", lines=True)
        .set_index("example_id")
        .loc[train_ids]
    )
    validation_frame = (
        pd.read_json(data_dir / "envent_validation.jsonl", lines=True)
        .set_index("example_id")
        .loc[validation_ids]
    )
    train_keep = np.asarray(
        [
            broad_cue_free(text, emotion)
            for text, emotion in zip(
                train_frame["text"], train_frame["emotion"], strict=True
            )
        ]
    )
    validation_keep = np.asarray(
        [
            broad_cue_free(text, emotion)
            for text, emotion in zip(
                validation_frame["text"], validation_frame["emotion"], strict=True
            )
        ]
    )
    rng = np.random.default_rng(SEED)
    eligible = np.flatnonzero(train_keep)
    smallest = min(int(np.sum(train_y[eligible] == emotion)) for emotion in EMOTIONS)
    selected = np.concatenate(
        [
            rng.choice(
                eligible[train_y[eligible] == emotion],
                size=smallest,
                replace=False,
            )
            for emotion in EMOTIONS
        ]
    )
    layers, summary = evaluate_layers(
        train_x[selected],
        train_y[selected],
        validation_x[validation_keep],
        validation_y[validation_keep],
    )
    model_result_dir = result_dir / safe_model_name(model_id)
    strict_dir = model_result_dir / "robustness_strict_cues"
    write_probe_results(strict_dir.parent, strict_dir.name, layers, summary)

    primary = json.loads((model_result_dir / "probe_summary.json").read_text())
    best_layer = int(primary["best_layer"])
    shuffle_scores = []
    for repeat in range(5):
        shuffled = np.random.default_rng(SEED + 4000 + repeat).permutation(train_y)
        probe = make_probe()
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            probe.fit(train_x[:, best_layer].astype(np.float64), shuffled)
            predictions = probe.predict(
                validation_x[:, best_layer].astype(np.float64)
            )
        shuffle_scores.append(
            float(balanced_accuracy_score(validation_y, predictions))
        )
    robustness = {
        "model_id": model_id,
        "broad_cues": BROAD_CUES,
        "strict_train_examples_per_class": smallest,
        "strict_validation_examples": int(validation_keep.sum()),
        "strict_probe_summary": summary,
        "shuffled_label_best_layer": best_layer,
        "shuffled_label_validation_scores": shuffle_scores,
        "shuffled_label_validation_mean": float(np.mean(shuffle_scores)),
    }
    write_json(model_result_dir / "probe_robustness.json", robustness)
    return robustness
