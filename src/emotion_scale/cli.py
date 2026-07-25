"""Command-line entry points for the staged study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import build_analysis
from .artifacts import (
    load_activation_artifact,
    safe_model_name,
    save_activation_artifact,
    write_probe_results,
)
from .causal import (
    estimate_and_save_directions,
    run_fluency,
    run_necessity,
    run_sufficiency,
    validate_evaluator,
)
from .constants import SEED
from .data import load_prepared_split, write_envent_manifests
from .modeling import extract_last_token_hidden_states, load_model, release_model
from .probing import evaluate_layers
from .robustness import run_probe_robustness
from .util import runtime_metadata, set_seed, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "artifacts" / "data"
DEFAULT_ACTIVATION_DIR = ROOT / "artifacts" / "activations"
DEFAULT_DIRECTION_DIR = ROOT / "artifacts" / "directions"
DEFAULT_RESULT_DIR = ROOT / "results"
DEFAULT_SEV_PATH = ROOT / "external" / "EmotionCircuits-LLM" / "data" / "sev.jsonl"
DEFAULT_TEST_PATH = (
    ROOT / "external" / "EmotionCircuits-LLM" / "data" / "test_set.jsonl"
)


def prepare_envent(args: argparse.Namespace) -> None:
    manifest = write_envent_manifests(
        source_csv=args.source_csv,
        output_dir=args.output_dir,
        max_per_emotion=args.max_per_emotion,
    )
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))


def extract(args: argparse.Namespace) -> None:
    set_seed(SEED)
    frame = load_prepared_split(args.data_dir, args.split)
    if args.max_per_emotion is not None:
        smallest = min(args.max_per_emotion, frame.groupby("emotion").size().min())
        frame = (
            frame.groupby("emotion", group_keys=False)
            .sample(n=smallest, random_state=SEED)
            .reset_index(drop=True)
        )
    loaded = load_model(
        args.model,
        device_name=args.device,
        dtype_name=args.dtype,
    )
    try:
        activations, _ = extract_last_token_hidden_states(
            loaded,
            frame["text"].tolist(),
            batch_size=args.batch_size,
        )
        save_activation_artifact(
            output_dir=args.output_dir,
            model_id=args.model,
            split=args.split,
            activations=activations,
            examples=frame,
            metadata={
                "seed": SEED,
                "device": str(loaded.device),
                "dtype": str(loaded.dtype),
                "model_revision": loaded.revision,
                "source_data": {
                    "path": str(args.data_dir / f"envent_{args.split}.jsonl"),
                    "sha256": sha256_file(args.data_dir / f"envent_{args.split}.jsonl"),
                },
                "arguments": {
                    "batch_size": args.batch_size,
                    "max_per_emotion": args.max_per_emotion,
                    "device": args.device,
                    "dtype": args.dtype,
                },
                "runtime": runtime_metadata(),
            },
        )
        print(
            json.dumps(
                {
                    "model": args.model,
                    "split": args.split,
                    "shape": list(activations.shape),
                },
                indent=2,
            )
        )
    finally:
        release_model(loaded)


def probe(args: argparse.Namespace) -> None:
    train_x, train_y, _ = load_activation_artifact(args.activation_dir, args.model, "train")
    validation_x, validation_y, _ = load_activation_artifact(
        args.activation_dir,
        args.model,
        "validation",
    )
    layers, summary = evaluate_layers(train_x, train_y, validation_x, validation_y)
    write_probe_results(args.result_dir, args.model, layers, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def directions(args: argparse.Namespace) -> None:
    set_seed(SEED)
    loaded = load_model(
        args.model,
        device_name=args.device,
        dtype_name=args.dtype,
    )
    try:
        artifact = estimate_and_save_directions(
            loaded,
            args.sev_path,
            args.output_dir / safe_model_name(args.model),
            contexts=args.contexts,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        print(json.dumps({"model": args.model, "artifact": str(artifact)}, indent=2))
    finally:
        release_model(loaded)


def sufficiency(args: argparse.Namespace) -> None:
    set_seed(SEED)
    model_name = safe_model_name(args.model)
    loaded = load_model(
        args.model,
        device_name=args.device,
        dtype_name=args.dtype,
    )
    try:
        summary = run_sufficiency(
            loaded,
            args.model,
            args.direction_dir / model_name / "directions.npz",
            args.result_dir / model_name / "probe_summary.json",
            args.sev_path,
            args.test_path,
            args.result_dir / model_name,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            evaluator_device=args.evaluator_device,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        release_model(loaded)


def necessity(args: argparse.Namespace) -> None:
    set_seed(SEED)
    model_name = safe_model_name(args.model)
    loaded = load_model(
        args.model,
        device_name=args.device,
        dtype_name=args.dtype,
    )
    try:
        summary = run_necessity(
            loaded,
            args.model,
            args.direction_dir / model_name / "directions.npz",
            args.result_dir / model_name / "sufficiency_summary.json",
            args.test_path,
            args.result_dir / model_name,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            evaluator_device=args.evaluator_device,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        release_model(loaded)


def fluency(args: argparse.Namespace) -> None:
    set_seed(SEED)
    model_name = safe_model_name(args.model)
    loaded = load_model(
        args.model,
        device_name=args.device,
        dtype_name=args.dtype,
    )
    try:
        summary = run_fluency(
            loaded,
            args.model,
            args.direction_dir / model_name / "directions.npz",
            args.result_dir / model_name / "sufficiency_summary.json",
            args.test_path,
            args.result_dir / model_name,
            batch_size=args.batch_size,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        release_model(loaded)


def analyze(args: argparse.Namespace) -> None:
    summary = build_analysis(
        args.models,
        args.result_dir,
        args.direction_dir,
        args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def evaluator_validation(args: argparse.Namespace) -> None:
    model_name = safe_model_name(args.model)
    summary = validate_evaluator(
        args.model,
        args.direction_dir / model_name / "direction_responses.jsonl",
        args.result_dir / model_name / "necessity_generations_scored.csv",
        args.result_dir / model_name,
        evaluator_device=args.evaluator_device,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def robustness(args: argparse.Namespace) -> None:
    summary = run_probe_robustness(
        args.model,
        args.activation_dir,
        args.data_dir,
        args.result_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emotion-scale")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-envent")
    prepare.add_argument("--source-csv", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR)
    prepare.add_argument("--max-per-emotion", type=int)
    prepare.set_defaults(func=prepare_envent)

    extraction = subparsers.add_parser("extract")
    extraction.add_argument("--model", required=True)
    extraction.add_argument("--split", choices=["train", "validation"], required=True)
    extraction.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    extraction.add_argument("--output-dir", type=Path, default=DEFAULT_ACTIVATION_DIR)
    extraction.add_argument("--max-per-emotion", type=int)
    extraction.add_argument("--batch-size", type=int, default=4)
    extraction.add_argument("--device", default="auto")
    extraction.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    extraction.set_defaults(func=extract)

    probing = subparsers.add_parser("probe")
    probing.add_argument("--model", required=True)
    probing.add_argument("--activation-dir", type=Path, default=DEFAULT_ACTIVATION_DIR)
    probing.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    probing.set_defaults(func=probe)

    direction = subparsers.add_parser("directions")
    direction.add_argument("--model", required=True)
    direction.add_argument("--sev-path", type=Path, default=DEFAULT_SEV_PATH)
    direction.add_argument("--output-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    direction.add_argument("--contexts", type=int, default=24)
    direction.add_argument("--batch-size", type=int, default=8)
    direction.add_argument("--max-new-tokens", type=int, default=32)
    direction.add_argument("--device", default="auto")
    direction.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    direction.set_defaults(func=directions)

    causal = subparsers.add_parser("sufficiency")
    causal.add_argument("--model", required=True)
    causal.add_argument("--direction-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    causal.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    causal.add_argument("--sev-path", type=Path, default=DEFAULT_SEV_PATH)
    causal.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    causal.add_argument("--batch-size", type=int, default=8)
    causal.add_argument("--max-new-tokens", type=int, default=32)
    causal.add_argument("--device", default="auto")
    causal.add_argument("--evaluator-device", default="cpu")
    causal.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    causal.set_defaults(func=sufficiency)

    ablation = subparsers.add_parser("necessity")
    ablation.add_argument("--model", required=True)
    ablation.add_argument("--direction-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    ablation.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    ablation.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    ablation.add_argument("--batch-size", type=int, default=8)
    ablation.add_argument("--max-new-tokens", type=int, default=32)
    ablation.add_argument("--device", default="auto")
    ablation.add_argument("--evaluator-device", default="cpu")
    ablation.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    ablation.set_defaults(func=necessity)

    utility = subparsers.add_parser("fluency")
    utility.add_argument("--model", required=True)
    utility.add_argument("--direction-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    utility.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    utility.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    utility.add_argument("--batch-size", type=int, default=8)
    utility.add_argument("--device", default="auto")
    utility.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    utility.set_defaults(func=fluency)

    analysis = subparsers.add_parser("analyze")
    analysis.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ],
    )
    analysis.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    analysis.add_argument("--direction-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    analysis.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    analysis.set_defaults(func=analyze)

    validation = subparsers.add_parser("validate-evaluator")
    validation.add_argument("--model", required=True)
    validation.add_argument("--direction-dir", type=Path, default=DEFAULT_DIRECTION_DIR)
    validation.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    validation.add_argument("--evaluator-device", default="cpu")
    validation.set_defaults(func=evaluator_validation)

    robust = subparsers.add_parser("robustness")
    robust.add_argument("--model", required=True)
    robust.add_argument("--activation-dir", type=Path, default=DEFAULT_ACTIVATION_DIR)
    robust.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    robust.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    robust.set_defaults(func=robustness)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
