"""Fixed-specification layerwise probes and bootstrap intervals."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .constants import SEED


def make_probe() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )


@dataclass
class LayerProbeResult:
    layer: int
    train_cv_mean: float
    train_cv_std: float
    validation_balanced_accuracy: float
    iterations_used: int
    max_abs_coefficient: float
    finite_coefficients: bool


def bootstrap_balanced_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    iterations: int = 2000,
) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    classes = np.unique(labels)
    class_indices = {label: np.flatnonzero(labels == label) for label in classes}
    values = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sample_indices = np.concatenate(
            [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices.values()
            ]
        )
        values[index] = balanced_accuracy_score(
            labels[sample_indices],
            predictions[sample_indices],
        )
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def evaluate_layers(
    train_activations: np.ndarray,
    train_labels: np.ndarray,
    validation_activations: np.ndarray,
    validation_labels: np.ndarray,
) -> tuple[list[LayerProbeResult], dict[str, object]]:
    if train_activations.ndim != 3:
        raise ValueError("Expected train activations with shape [examples, layers, hidden].")
    if validation_activations.ndim != 3:
        raise ValueError("Expected validation activations with shape [examples, layers, hidden].")
    if train_activations.shape[1:] != validation_activations.shape[1:]:
        raise ValueError("Train and validation activation shapes do not match.")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results: list[LayerProbeResult] = []
    fitted: list[Pipeline] = []

    for layer in range(train_activations.shape[1]):
        # Residual-stream dimensions can combine large offsets with extremely
        # small variance. Float32 variance estimation can therefore amplify
        # roundoff during standardization; probes use float64 arithmetic.
        train_layer = np.asarray(train_activations[:, layer, :], dtype=np.float64)
        validation_layer = np.asarray(
            validation_activations[:, layer, :],
            dtype=np.float64,
        )
        if not np.isfinite(train_layer).all() or not np.isfinite(validation_layer).all():
            raise ValueError(f"Non-finite activation found at layer {layer}.")
        probe = make_probe()
        # Highly separable residual-stream features can make scikit-learn's
        # L-BFGS line search emit harmless overflow warnings. Run in-process so
        # the warning handling is deterministic, then explicitly verify the
        # fitted parameters instead of treating warning silence as evidence.
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            cv_scores = cross_val_score(
                probe,
                train_layer,
                train_labels,
                cv=folds,
                scoring="balanced_accuracy",
                n_jobs=1,
            )
            probe.fit(train_layer, train_labels)
            predictions = probe.predict(validation_layer)
        classifier = probe.named_steps["classifier"]
        coefficients = classifier.coef_
        finite_coefficients = bool(np.isfinite(coefficients).all())
        if not finite_coefficients:
            raise ValueError(f"Non-finite probe coefficient found at layer {layer}.")
        results.append(
            LayerProbeResult(
                layer=layer,
                train_cv_mean=float(cv_scores.mean()),
                train_cv_std=float(cv_scores.std()),
                validation_balanced_accuracy=float(
                    balanced_accuracy_score(validation_labels, predictions)
                ),
                iterations_used=int(np.max(classifier.n_iter_)),
                max_abs_coefficient=float(np.max(np.abs(coefficients))),
                finite_coefficients=finite_coefficients,
            )
        )
        fitted.append(probe)

    best_layer = max(results, key=lambda item: item.train_cv_mean).layer
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        best_predictions = fitted[best_layer].predict(
            np.asarray(validation_activations[:, best_layer, :], dtype=np.float64)
        )
    interval = bootstrap_balanced_accuracy(validation_labels, best_predictions)
    summary = {
        "selection_rule": "maximum five-fold training CV balanced accuracy",
        "best_layer": best_layer,
        "validation_balanced_accuracy": results[best_layer].validation_balanced_accuracy,
        "validation_bootstrap_95": list(interval),
        "embedding_validation_balanced_accuracy": results[0].validation_balanced_accuracy,
        "best_minus_embedding": (
            results[best_layer].validation_balanced_accuracy
            - results[0].validation_balanced_accuracy
        ),
        "chance": 1 / 6,
        "all_coefficients_finite": all(item.finite_coefficients for item in results),
        "maximum_iterations_used": max(item.iterations_used for item in results),
    }
    return results, summary
