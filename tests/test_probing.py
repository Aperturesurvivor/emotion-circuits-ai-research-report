from __future__ import annotations

import numpy as np

from emotion_scale.probing import bootstrap_balanced_accuracy, evaluate_layers


def test_bootstrap_perfect_predictions() -> None:
    labels = np.repeat(np.arange(6), 10)
    low, high = bootstrap_balanced_accuracy(labels, labels, iterations=50)
    assert low == 1.0
    assert high == 1.0


def test_layer_probe_finds_informative_layer() -> None:
    rng = np.random.default_rng(7)
    train_labels = np.repeat(np.arange(6), 20)
    validation_labels = np.repeat(np.arange(6), 10)
    train = rng.normal(size=(120, 3, 12)).astype(np.float32)
    validation = rng.normal(size=(60, 3, 12)).astype(np.float32)
    for label in range(6):
        train[train_labels == label, 2, label] += 7
        validation[validation_labels == label, 2, label] += 7

    layers, summary = evaluate_layers(train, train_labels, validation, validation_labels)
    assert len(layers) == 3
    assert summary["best_layer"] == 2
    assert summary["validation_balanced_accuracy"] > 0.95
