"""Aggregate statistical artifacts and produce publication figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .artifacts import safe_model_name
from .constants import EMOTIONS
from .util import write_json


def build_analysis(
    model_ids: list[str],
    result_dir: Path,
    direction_dir: Path,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    scale_rows = []

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for model_id in model_ids:
        name = safe_model_name(model_id)
        probe_frame = pd.read_csv(result_dir / name / "layer_probe_results.csv")
        summary = json.loads((result_dir / name / "probe_summary.json").read_text())
        relative_depth = probe_frame["layer"] / probe_frame["layer"].max()
        label = model_id.split("/")[-1]
        axis.plot(
            relative_depth,
            probe_frame["validation_balanced_accuracy"],
            marker="o",
            markersize=2.5,
            linewidth=1.5,
            label=label,
        )
        sufficiency_path = result_dir / name / "sufficiency_summary.json"
        sufficiency = (
            json.loads(sufficiency_path.read_text())
            if sufficiency_path.exists()
            else {}
        )
        scale_rows.append(
            {
                "model_id": model_id,
                "parameter_scale_b": 0.5 if "0.5B" in model_id else 1.5,
                "best_layer": summary["best_layer"],
                "probe_balanced_accuracy": summary["validation_balanced_accuracy"],
                "probe_bootstrap_low": summary["validation_bootstrap_95"][0],
                "probe_bootstrap_high": summary["validation_bootstrap_95"][1],
                "causal_target_probability_gain": sufficiency.get(
                    "mean_target_minus_baseline"
                ),
                "all_emotions_pass_h3": sufficiency.get("all_emotions_pass_h3"),
            }
        )
    axis.axhline(1 / 6, color="black", linestyle="--", linewidth=1, label="Chance")
    axis.set(
        xlabel="Relative depth",
        ylabel="Held-out balanced accuracy",
        title="Emotion information becomes increasingly decodable with depth",
        ylim=(0.1, 0.8),
    )
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / "probe_by_depth.pdf")
    figure.savefig(output_dir / "probe_by_depth.png", dpi=220)
    plt.close(figure)

    causal_rows = []
    for model_id in model_ids:
        name = safe_model_name(model_id)
        path = result_dir / name / "sufficiency_summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        for item in summary["comparisons"]:
            if item["comparison"] != "target_minus_baseline":
                continue
            causal_rows.append(
                {
                    "model": model_id.split("/")[-1],
                    "emotion": item["emotion"],
                    "mean": item["mean_difference"],
                    "low": item["bootstrap_95"][0],
                    "high": item["bootstrap_95"][1],
                }
            )
    if causal_rows:
        causal_frame = pd.DataFrame(causal_rows)
        models = causal_frame["model"].unique()
        x = np.arange(len(EMOTIONS))
        width = 0.8 / len(models)
        figure, axis = plt.subplots(figsize=(8.2, 4.4))
        for model_index, model in enumerate(models):
            subset = causal_frame.set_index(["model", "emotion"]).loc[model]
            subset = subset.loc[list(EMOTIONS)]
            positions = x - 0.4 + width / 2 + model_index * width
            errors = np.vstack(
                [subset["mean"] - subset["low"], subset["high"] - subset["mean"]]
            )
            axis.bar(
                positions,
                subset["mean"],
                width=width,
                yerr=errors,
                capsize=2,
                label=model,
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set_xticks(x, EMOTIONS, rotation=30, ha="right")
        axis.set(
            ylabel="Target probability change",
            title="Held-out causal steering effects with 95% bootstrap intervals",
        )
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(output_dir / "causal_effects.pdf")
        figure.savefig(output_dir / "causal_effects.png", dpi=220)
        plt.close(figure)

    for model_id in model_ids:
        name = safe_model_name(model_id)
        direction_path = direction_dir / name / "directions.npz"
        summary_path = result_dir / name / "probe_summary.json"
        if not direction_path.exists() or not summary_path.exists():
            continue
        directions = np.load(direction_path)["directions"]
        best_layer = int(json.loads(summary_path.read_text())["best_layer"])
        matrix = directions[:, best_layer] @ directions[:, best_layer].T
        figure, axis = plt.subplots(figsize=(5.4, 4.6))
        sns.heatmap(
            matrix,
            vmin=-1,
            vmax=1,
            center=0,
            cmap="vlag",
            xticklabels=EMOTIONS,
            yticklabels=EMOTIONS,
            square=True,
            ax=axis,
        )
        axis.set_title(f"Direction cosine similarity: {model_id.split('/')[-1]}")
        figure.tight_layout()
        figure.savefig(output_dir / f"{name}_direction_cosines.pdf")
        figure.savefig(output_dir / f"{name}_direction_cosines.png", dpi=220)
        plt.close(figure)

    scale_frame = pd.DataFrame(scale_rows).sort_values("parameter_scale_b")
    scale_frame.to_csv(output_dir / "scale_summary.csv", index=False)
    summary = {"models": scale_frame.to_dict(orient="records")}
    write_json(output_dir / "analysis_summary.json", summary)
    return summary
