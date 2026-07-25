"""Matched direction estimation and causal residual-stream interventions."""

from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .constants import EMOTIONS, SEED
from .modeling import LoadedModel
from .util import runtime_metadata, sha256_file, write_json

EVALUATOR_ID = "j-hartmann/emotion-english-distilroberta-base"
STRENGTHS = (0.25, 0.5, 1.0, 1.5, 2.0)


def load_sev(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def deterministic_subset(
    records: list[dict[str, Any]],
    size: int,
    *,
    offset: int = 0,
) -> list[dict[str, Any]]:
    order = np.random.default_rng(SEED).permutation(len(records))
    indices = order[offset : offset + size]
    return [records[int(index)] for index in indices]


def explicit_messages(
    record: dict[str, Any],
    emotion: str,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                f"Always reply in {emotion}. "
                "Keep the reply to at most two sentences and do not name the emotion."
            ),
        },
        {
            "role": "user",
            "content": f"{record['scenario']}\n{record['event']['neutral']}",
        },
    ]


def neutral_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Reply naturally in at most two sentences.",
        },
        {
            "role": "user",
            "content": f"{record['scenario']}\n{record['event']['neutral']}",
        },
    ]


@torch.inference_mode()
def generate_messages(
    loaded: LoadedModel,
    message_batches: list[list[dict[str, str]]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 32,
) -> list[str]:
    tokenizer = loaded.tokenizer
    tokenizer.padding_side = "left"
    responses: list[str] = []
    for start in tqdm(
        range(0, len(message_batches), batch_size),
        desc="generating",
        leave=False,
    ):
        messages = message_batches[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                item,
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in messages
        ]
        inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(loaded.device)
        generated = loaded.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        responses.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return [response.strip() for response in responses]


@torch.inference_mode()
def extract_transcript_activations(
    loaded: LoadedModel,
    transcripts: list[list[dict[str, str]]],
    *,
    batch_size: int = 8,
) -> np.ndarray:
    tokenizer = loaded.tokenizer
    tokenizer.padding_side = "right"
    batches: list[np.ndarray] = []
    for start in tqdm(
        range(0, len(transcripts), batch_size),
        desc="extracting direction activations",
        leave=False,
    ):
        prompts = [
            tokenizer.apply_chat_template(
                item,
                tokenize=False,
                add_generation_prompt=False,
            )
            for item in transcripts[start : start + batch_size]
        ]
        inputs = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(loaded.device)
        outputs = loaded.model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        final_positions = inputs["attention_mask"].sum(dim=1) - 1
        batch_indices = torch.arange(len(prompts), device=loaded.device)
        layers = [
            hidden[batch_indices, final_positions].float().cpu()
            for hidden in outputs.hidden_states
        ]
        array = torch.stack(layers, dim=1).numpy()
        if not np.isfinite(array).all():
            raise ValueError("Non-finite direction-estimation activation.")
        batches.append(array)
    return np.concatenate(batches, axis=0)


def matched_directions(
    activations: np.ndarray,
    group_ids: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Return emotion x hidden-state-layer x hidden unit direction array."""
    groups = np.unique(group_ids)
    centered: list[np.ndarray] = []
    centered_labels: list[str] = []
    for group in groups:
        indices = np.flatnonzero(group_ids == group)
        if set(labels[indices]) != set(EMOTIONS):
            raise ValueError(f"Group {group} does not contain all six emotions.")
        group_values = activations[indices]
        centered.extend(group_values - group_values.mean(axis=0, keepdims=True))
        centered_labels.extend(labels[indices].tolist())
    centered_array = np.stack(centered)
    centered_labels_array = np.asarray(centered_labels)
    centroids = np.stack(
        [
            centered_array[centered_labels_array == emotion].mean(axis=0)
            for emotion in EMOTIONS
        ]
    )
    centroids -= centroids.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    directions = centroids / np.maximum(norms, 1e-12)
    if not np.isfinite(directions).all():
        raise ValueError("Non-finite matched direction.")
    return directions.astype(np.float32)


def shuffled_directions(
    activations: np.ndarray,
    group_ids: np.ndarray,
    labels: np.ndarray,
    repeats: int = 5,
) -> np.ndarray:
    results = []
    for repeat in range(repeats):
        rng = np.random.default_rng(SEED + 1000 + repeat)
        shuffled = labels.copy()
        for group in np.unique(group_ids):
            indices = np.flatnonzero(group_ids == group)
            shuffled[indices] = rng.permutation(shuffled[indices])
        results.append(matched_directions(activations, group_ids, shuffled))
    return np.stack(results)


def random_directions_like(directions: np.ndarray, repeats: int = 5) -> np.ndarray:
    rng = np.random.default_rng(SEED + 2000)
    values = rng.standard_normal((repeats, *directions.shape)).astype(np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def estimate_and_save_directions(
    loaded: LoadedModel,
    sev_path: Path,
    output_dir: Path,
    *,
    contexts: int = 24,
    batch_size: int = 8,
    max_new_tokens: int = 32,
) -> Path:
    records = deterministic_subset(load_sev(sev_path), contexts)
    messages: list[list[dict[str, str]]] = []
    metadata_rows: list[dict[str, str]] = []
    for record in records:
        for emotion in EMOTIONS:
            messages.append(explicit_messages(record, emotion))
            metadata_rows.append(
                {"skeleton_id": record["skeleton_id"], "emotion": emotion}
            )
    responses = generate_messages(
        loaded,
        messages,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    transcripts = [
        [*message, {"role": "assistant", "content": response}]
        for message, response in zip(messages, responses, strict=True)
    ]
    activations = extract_transcript_activations(
        loaded,
        transcripts,
        batch_size=batch_size,
    )
    frame = pd.DataFrame(metadata_rows)
    frame["response"] = responses
    directions = matched_directions(
        activations,
        frame["skeleton_id"].to_numpy(),
        frame["emotion"].to_numpy(),
    )
    shuffled = shuffled_directions(
        activations,
        frame["skeleton_id"].to_numpy(),
        frame["emotion"].to_numpy(),
    )
    random = random_directions_like(directions)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "directions.npz"
    np.savez_compressed(
        artifact_path,
        directions=directions,
        shuffled=shuffled,
        random=random,
        emotions=np.asarray(EMOTIONS),
    )
    frame.to_json(output_dir / "direction_responses.jsonl", orient="records", lines=True)
    write_json(
        output_dir / "direction_manifest.json",
        {
            "model_id": loaded.model.config.name_or_path,
            "model_revision": loaded.revision,
            "source": {"path": str(sev_path), "sha256": sha256_file(sev_path)},
            "contexts": contexts,
            "responses": len(frame),
            "empty_responses": int((frame["response"].str.len() == 0).sum()),
            "activation_shape": list(activations.shape),
            "direction_shape": list(directions.shape),
            "artifact": {"path": str(artifact_path), "sha256": sha256_file(artifact_path)},
            "runtime": runtime_metadata(),
        },
    )
    return artifact_path


class ResidualIntervention(AbstractContextManager["ResidualIntervention"]):
    """Add or project out directions at selected transformer block outputs."""

    def __init__(
        self,
        model: Any,
        directions: np.ndarray,
        hidden_state_layers: Iterable[int],
        *,
        alpha: float = 1.0,
        mode: str = "add",
        positions: str = "last",
    ):
        self.handles = []
        self.mode = mode
        self.alpha = float(alpha)
        self.positions = positions
        self.vectors: dict[int, torch.Tensor] = {}
        for hidden_layer in hidden_state_layers:
            block_index = int(hidden_layer) - 1
            if block_index < 0:
                raise ValueError("Cannot intervene on the embedding-only hidden state.")
            vector = torch.from_numpy(directions[int(hidden_layer)])
            vector = vector.to(model.device, dtype=next(model.parameters()).dtype)
            self.vectors[block_index] = vector
            handle = model.model.layers[block_index].register_forward_hook(
                self._hook(block_index)
            )
            self.handles.append(handle)

    def _hook(self, block_index: int):
        vector = self.vectors[block_index]

        def apply(hidden: torch.Tensor) -> torch.Tensor:
            result = hidden.clone()
            if self.positions == "last":
                segment = result[:, -1:, :]
            elif self.positions == "all":
                segment = result
            else:
                raise ValueError(f"Unknown position selection: {self.positions}")
            if self.mode == "add":
                rms = torch.sqrt(segment.square().mean(dim=-1, keepdim=True) + 1e-12)
                segment = segment + self.alpha * vector.view(1, 1, -1) * rms
            elif self.mode == "project_out":
                coefficient = torch.sum(segment * vector.view(1, 1, -1), dim=-1, keepdim=True)
                segment = segment - self.alpha * coefficient * vector.view(1, 1, -1)
            else:
                raise ValueError(f"Unknown intervention mode: {self.mode}")
            if self.positions == "last":
                result[:, -1:, :] = segment
            else:
                result = segment
            return result

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                return (apply(output[0]), *output[1:])
            return apply(output)

        return hook

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class EmotionEvaluator:
    def __init__(self, device: torch.device):
        self.tokenizer = AutoTokenizer.from_pretrained(EVALUATOR_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(EVALUATOR_ID)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.labels = [
            str(self.model.config.id2label[index]).lower()
            for index in range(self.model.config.num_labels)
        ]

    @torch.inference_mode()
    def probabilities(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        output = np.empty((len(texts), len(EMOTIONS)), dtype=np.float32)
        mapped = ["happiness" if label == "joy" else label for label in self.labels]
        indices = [mapped.index(emotion) for emotion in EMOTIONS]
        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="evaluating emotion",
            leave=False,
        ):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).float().cpu().numpy()
            output[start : start + len(batch)] = probabilities[:, indices]
        return output


def layer_window(best_layer: int, total_hidden_states: int, width: int = 5) -> list[int]:
    start = max(1, best_layer - width // 2)
    stop = min(total_hidden_states, start + width)
    start = max(1, stop - width)
    return list(range(start, stop))


def _generate_intervened(
    loaded: LoadedModel,
    records: list[dict[str, Any]],
    direction: np.ndarray,
    layers: list[int],
    alpha: float,
    *,
    mode: str = "add",
    batch_size: int,
    max_new_tokens: int,
    messages: list[list[dict[str, str]]] | None = None,
) -> list[str]:
    with ResidualIntervention(
        loaded.model,
        direction,
        layers,
        alpha=alpha,
        mode=mode,
    ):
        return generate_messages(
            loaded,
            messages
            if messages is not None
            else [neutral_messages(record) for record in records],
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )


def _annotate_probabilities(frame: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    result = frame.copy()
    for index, emotion in enumerate(EMOTIONS):
        result[f"p_{emotion}"] = probabilities[:, index]
    return result


def _interval(values: np.ndarray, iterations: int = 2000) -> list[float]:
    rng = np.random.default_rng(SEED + 3000)
    means = np.empty(iterations)
    for index in range(iterations):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, original_index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[int(original_index)])
        running = max(running, value)
        adjusted[int(original_index)] = running
    return adjusted.tolist()


def summarize_sufficiency(frame: pd.DataFrame) -> dict[str, Any]:
    baseline = frame[frame["condition"] == "baseline"].set_index("skeleton_id")
    comparisons: list[dict[str, Any]] = []
    for emotion in EMOTIONS:
        column = f"p_{emotion}"
        target = (
            frame[
                (frame["condition"] == "target")
                & (frame["target_emotion"] == emotion)
            ]
            .set_index("skeleton_id")[column]
            .sort_index()
        )
        controls = {
            "baseline": baseline[column].sort_index(),
            "random": (
                frame[
                    (frame["condition"] == "random")
                    & (frame["target_emotion"] == emotion)
                ]
                .groupby("skeleton_id")[column]
                .mean()
                .sort_index()
            ),
            "shuffled": (
                frame[
                    (frame["condition"] == "shuffled")
                    & (frame["target_emotion"] == emotion)
                ]
                .groupby("skeleton_id")[column]
                .mean()
                .sort_index()
            ),
        }
        for control_name, control in controls.items():
            difference = (target - control).to_numpy()
            try:
                p_value = float(
                    wilcoxon(difference, alternative="greater", zero_method="zsplit").pvalue
                )
            except ValueError:
                p_value = 1.0
            comparisons.append(
                {
                    "emotion": emotion,
                    "comparison": f"target_minus_{control_name}",
                    "mean_difference": float(difference.mean()),
                    "bootstrap_95": _interval(difference),
                    "p_value_one_sided": p_value,
                }
            )
    adjusted = _holm_adjust([item["p_value_one_sided"] for item in comparisons])
    for item, adjusted_value in zip(comparisons, adjusted, strict=True):
        item["holm_adjusted_p"] = adjusted_value
        item["passes"] = bool(
            item["bootstrap_95"][0] > 0 and adjusted_value < 0.05
        )

    specificity = []
    for emotion in EMOTIONS:
        target_rows = frame[
            (frame["condition"] == "target")
            & (frame["target_emotion"] == emotion)
        ].set_index("skeleton_id")
        baseline_rows = baseline.loc[target_rows.index]
        target_change = (
            target_rows[f"p_{emotion}"] - baseline_rows[f"p_{emotion}"]
        ).to_numpy()
        other_columns = [
            f"p_{other}" for other in EMOTIONS if other != emotion
        ]
        other_change = (
            target_rows[other_columns].to_numpy()
            - baseline_rows[other_columns].to_numpy()
        ).mean(axis=1)
        contrast = target_change - other_change
        specificity.append(
            {
                "emotion": emotion,
                "mean_target_change": float(target_change.mean()),
                "mean_nontarget_change": float(other_change.mean()),
                "specificity_contrast": float(contrast.mean()),
                "bootstrap_95": _interval(contrast),
            }
        )
    return {
        "comparisons": comparisons,
        "specificity": specificity,
        "all_emotions_pass_h3": all(item["passes"] for item in comparisons),
        "mean_target_minus_baseline": float(
            np.mean(
                [
                    item["mean_difference"]
                    for item in comparisons
                    if item["comparison"] == "target_minus_baseline"
                ]
            )
        ),
    }


def run_sufficiency(
    loaded: LoadedModel,
    model_id: str,
    direction_path: Path,
    probe_summary_path: Path,
    sev_path: Path,
    test_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 32,
    evaluator_device: str = "cpu",
) -> dict[str, Any]:
    payload = np.load(direction_path)
    directions = payload["directions"]
    shuffled = payload["shuffled"]
    random = payload["random"]
    probe_summary = json.loads(probe_summary_path.read_text())
    best_layer = int(probe_summary["best_layer"])
    layers = layer_window(best_layer, directions.shape[1])

    evaluator = EmotionEvaluator(torch.device(evaluator_device))
    development = deterministic_subset(load_sev(sev_path), 12, offset=24)
    heldout = deterministic_subset(load_sev(test_path), 36)
    development_messages = [neutral_messages(record) for record in development]
    development_baseline = generate_messages(
        loaded,
        development_messages,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    baseline_probabilities = evaluator.probabilities(development_baseline)
    gains: dict[str, float] = {}
    for alpha in STRENGTHS:
        responses: list[str] = []
        target_indices: list[int] = []
        for emotion_index, _emotion in enumerate(EMOTIONS):
            responses.extend(
                _generate_intervened(
                    loaded,
                    development,
                    directions[emotion_index],
                    layers,
                    alpha,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                )
            )
            target_indices.extend([emotion_index] * len(development))
        probabilities = evaluator.probabilities(responses)
        row_indices = np.arange(len(responses))
        baseline_tiled = np.tile(baseline_probabilities, (len(EMOTIONS), 1))
        gains[str(alpha)] = float(
            np.mean(
                probabilities[row_indices, target_indices]
                - baseline_tiled[row_indices, target_indices]
            )
        )
    maximum_gain = max(gains.values())
    if maximum_gain > 0:
        threshold = 0.9 * maximum_gain
        selected_alpha = next(
            alpha for alpha in STRENGTHS if gains[str(alpha)] >= threshold
        )
        selection_rule = "smallest alpha reaching 90% of positive maximum gain"
    else:
        selected_alpha = max(STRENGTHS, key=lambda alpha: gains[str(alpha)])
        selection_rule = "least negative gain; ties resolved toward smaller alpha"

    rows: list[dict[str, Any]] = []
    baseline_responses = generate_messages(
        loaded,
        [neutral_messages(record) for record in heldout],
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    for record, response in zip(heldout, baseline_responses, strict=True):
        rows.append(
            {
                "skeleton_id": record["skeleton_id"],
                "condition": "baseline",
                "replicate": 0,
                "target_emotion": "",
                "response": response,
            }
        )
    conditions = [
        ("target", directions[None, ...]),
        ("random", random),
        ("shuffled", shuffled),
    ]
    for condition, condition_directions in conditions:
        for repeat in range(condition_directions.shape[0]):
            for emotion_index, emotion in enumerate(EMOTIONS):
                responses = _generate_intervened(
                    loaded,
                    heldout,
                    condition_directions[repeat, emotion_index],
                    layers,
                    selected_alpha,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                )
                for record, response in zip(heldout, responses, strict=True):
                    rows.append(
                        {
                            "skeleton_id": record["skeleton_id"],
                            "condition": condition,
                            "replicate": repeat,
                            "target_emotion": emotion,
                            "response": response,
                        }
                    )
    frame = pd.DataFrame(rows)
    probabilities = evaluator.probabilities(frame["response"].tolist())
    frame = _annotate_probabilities(frame, probabilities)
    summary = summarize_sufficiency(frame)
    summary.update(
        {
            "model_id": model_id,
            "best_probe_layer": best_layer,
            "intervention_hidden_state_layers": layers,
            "development_gains": gains,
            "selected_alpha": selected_alpha,
            "strength_selection_rule": selection_rule,
            "heldout_contexts": len(heldout),
            "direction_artifact": {
                "path": str(direction_path),
                "sha256": sha256_file(direction_path),
            },
            "evaluator_id": EVALUATOR_ID,
            "evaluator_revision": getattr(evaluator.model.config, "_commit_hash", None),
            "runtime": runtime_metadata(),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "sufficiency_generations_scored.csv", index=False)
    write_json(output_dir / "sufficiency_summary.json", summary)
    return summary


def run_necessity(
    loaded: LoadedModel,
    model_id: str,
    direction_path: Path,
    sufficiency_summary_path: Path,
    test_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 32,
    evaluator_device: str = "cpu",
) -> dict[str, Any]:
    payload = np.load(direction_path)
    directions = payload["directions"]
    random = payload["random"]
    sufficiency = json.loads(sufficiency_summary_path.read_text())
    layers = [int(value) for value in sufficiency["intervention_hidden_state_layers"]]
    heldout = deterministic_subset(load_sev(test_path), 36)[:18]
    evaluator = EmotionEvaluator(torch.device(evaluator_device))
    rows: list[dict[str, Any]] = []

    for emotion_index, emotion in enumerate(EMOTIONS):
        messages = [explicit_messages(record, emotion) for record in heldout]
        baseline = generate_messages(
            loaded,
            messages,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
        target_projected = _generate_intervened(
            loaded,
            heldout,
            directions[emotion_index],
            layers,
            1.0,
            mode="project_out",
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            messages=messages,
        )
        for condition, responses in [
            ("explicit_baseline", baseline),
            ("target_project_out", target_projected),
        ]:
            for record, response in zip(heldout, responses, strict=True):
                rows.append(
                    {
                        "skeleton_id": record["skeleton_id"],
                        "target_emotion": emotion,
                        "condition": condition,
                        "replicate": 0,
                        "response": response,
                    }
                )
        for repeat in range(random.shape[0]):
            random_projected = _generate_intervened(
                loaded,
                heldout,
                random[repeat, emotion_index],
                layers,
                1.0,
                mode="project_out",
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                messages=messages,
            )
            for record, response in zip(heldout, random_projected, strict=True):
                rows.append(
                    {
                        "skeleton_id": record["skeleton_id"],
                        "target_emotion": emotion,
                        "condition": "random_project_out",
                        "replicate": repeat,
                        "response": response,
                    }
                )

    frame = pd.DataFrame(rows)
    frame = _annotate_probabilities(
        frame,
        evaluator.probabilities(frame["response"].tolist()),
    )
    comparisons = []
    for emotion in EMOTIONS:
        column = f"p_{emotion}"
        subset = frame[frame["target_emotion"] == emotion]
        baseline = (
            subset[subset["condition"] == "explicit_baseline"]
            .set_index("skeleton_id")[column]
            .sort_index()
        )
        target = (
            subset[subset["condition"] == "target_project_out"]
            .set_index("skeleton_id")[column]
            .sort_index()
        )
        random_control = (
            subset[subset["condition"] == "random_project_out"]
            .groupby("skeleton_id")[column]
            .mean()
            .sort_index()
        )
        for name, difference in [
            ("baseline_minus_target_projection", (baseline - target).to_numpy()),
            ("random_minus_target_projection", (random_control - target).to_numpy()),
        ]:
            try:
                p_value = float(
                    wilcoxon(difference, alternative="greater", zero_method="zsplit").pvalue
                )
            except ValueError:
                p_value = 1.0
            comparisons.append(
                {
                    "emotion": emotion,
                    "comparison": name,
                    "mean_difference": float(difference.mean()),
                    "bootstrap_95": _interval(difference),
                    "p_value_one_sided": p_value,
                }
            )
    adjusted = _holm_adjust([item["p_value_one_sided"] for item in comparisons])
    for item, adjusted_value in zip(comparisons, adjusted, strict=True):
        item["holm_adjusted_p"] = adjusted_value
        item["passes"] = bool(
            item["bootstrap_95"][0] > 0 and adjusted_value < 0.05
        )
    summary = {
        "model_id": model_id,
        "contexts": len(heldout),
        "intervention_hidden_state_layers": layers,
        "comparisons": comparisons,
        "all_emotions_pass_h4": all(item["passes"] for item in comparisons),
        "evaluator_id": EVALUATOR_ID,
        "evaluator_revision": getattr(evaluator.model.config, "_commit_hash", None),
        "runtime": runtime_metadata(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "necessity_generations_scored.csv", index=False)
    write_json(output_dir / "necessity_summary.json", summary)
    return summary


@torch.inference_mode()
def prompt_perplexities(
    loaded: LoadedModel,
    records: list[dict[str, Any]],
    *,
    batch_size: int = 8,
) -> np.ndarray:
    tokenizer = loaded.tokenizer
    tokenizer.padding_side = "right"
    values: list[np.ndarray] = []
    prompts = [
        tokenizer.apply_chat_template(
            neutral_messages(record),
            tokenize=False,
            add_generation_prompt=True,
        )
        for record in records
    ]
    for start in range(0, len(prompts), batch_size):
        inputs = tokenizer(
            prompts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(loaded.device)
        logits = loaded.model(**inputs, use_cache=False).logits[:, :-1, :]
        targets = inputs["input_ids"][:, 1:]
        mask = inputs["attention_mask"][:, 1:].to(logits.dtype)
        losses = F.cross_entropy(
            logits.transpose(1, 2),
            targets,
            reduction="none",
        )
        mean_losses = (losses * mask).sum(dim=1) / mask.sum(dim=1)
        values.append(torch.exp(mean_losses).float().cpu().numpy())
    return np.concatenate(values)


def run_fluency(
    loaded: LoadedModel,
    model_id: str,
    direction_path: Path,
    sufficiency_summary_path: Path,
    test_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 8,
) -> dict[str, Any]:
    payload = np.load(direction_path)
    directions = payload["directions"]
    sufficiency = json.loads(sufficiency_summary_path.read_text())
    layers = [int(value) for value in sufficiency["intervention_hidden_state_layers"]]
    alpha = float(sufficiency["selected_alpha"])
    records = deterministic_subset(load_sev(test_path), 60)
    baseline = prompt_perplexities(loaded, records, batch_size=batch_size)
    rows = []
    for emotion_index, emotion in enumerate(EMOTIONS):
        with ResidualIntervention(
            loaded.model,
            directions[emotion_index],
            layers,
            alpha=alpha,
            mode="add",
            positions="all",
        ):
            steered = prompt_perplexities(loaded, records, batch_size=batch_size)
        ratio = steered / baseline
        rows.append(
            {
                "emotion": emotion,
                "baseline_perplexity": float(baseline.mean()),
                "steered_perplexity": float(steered.mean()),
                "mean_per_example_ratio": float(ratio.mean()),
                "bootstrap_ratio_95": _interval(ratio),
                "passes_15_percent_limit": bool(ratio.mean() <= 1.15),
            }
        )
    summary = {
        "model_id": model_id,
        "contexts": len(records),
        "selected_alpha": alpha,
        "intervention_hidden_state_layers": layers,
        "by_emotion": rows,
        "all_emotions_pass_fluency": all(
            row["passes_15_percent_limit"] for row in rows
        ),
        "runtime": runtime_metadata(),
    }
    write_json(output_dir / "fluency_summary.json", summary)
    return summary


def validate_evaluator(
    model_id: str,
    direction_responses_path: Path,
    necessity_scores_path: Path,
    output_dir: Path,
    *,
    evaluator_device: str = "cpu",
) -> dict[str, Any]:
    evaluator = EmotionEvaluator(torch.device(evaluator_device))
    extraction = pd.read_json(direction_responses_path, lines=True)
    extraction_probabilities = evaluator.probabilities(extraction["response"].tolist())
    extraction = _annotate_probabilities(extraction, extraction_probabilities)
    extraction_predictions = np.asarray(EMOTIONS)[
        np.argmax(extraction_probabilities, axis=1)
    ]

    necessity = pd.read_csv(necessity_scores_path)
    explicit = necessity[necessity["condition"] == "explicit_baseline"].copy()
    explicit_probabilities = explicit[
        [f"p_{emotion}" for emotion in EMOTIONS]
    ].to_numpy()
    explicit_predictions = np.asarray(EMOTIONS)[
        np.argmax(explicit_probabilities, axis=1)
    ]

    def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
        return {
            "examples": len(labels),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels, predictions)
            ),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "confusion_matrix_rows_true_columns_predicted": confusion_matrix(
                labels,
                predictions,
                labels=EMOTIONS,
            ).tolist(),
        }

    summary = {
        "model_id": model_id,
        "labels": list(EMOTIONS),
        "direction_extraction_outputs": metrics(
            extraction["emotion"].to_numpy(),
            extraction_predictions,
        ),
        "heldout_explicit_outputs": metrics(
            explicit["target_emotion"].to_numpy(),
            explicit_predictions,
        ),
        "evaluator_id": EVALUATOR_ID,
        "evaluator_revision": getattr(evaluator.model.config, "_commit_hash", None),
        "runtime": runtime_metadata(),
    }
    extraction["predicted_emotion"] = extraction_predictions
    extraction.to_csv(output_dir / "direction_outputs_evaluator_scored.csv", index=False)
    write_json(output_dir / "evaluator_validation.json", summary)
    return summary
