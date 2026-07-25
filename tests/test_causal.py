import numpy as np

from emotion_scale.causal import deterministic_subset, matched_directions
from emotion_scale.constants import EMOTIONS


def test_deterministic_subsets_are_disjoint_by_offset() -> None:
    records = [{"skeleton_id": str(index)} for index in range(50)]
    first = deterministic_subset(records, 12, offset=0)
    second = deterministic_subset(records, 12, offset=12)
    assert {item["skeleton_id"] for item in first}.isdisjoint(
        {item["skeleton_id"] for item in second}
    )


def test_matched_directions_are_unit_norm() -> None:
    rng = np.random.default_rng(4)
    groups = np.repeat(["a", "b", "c"], len(EMOTIONS))
    labels = np.tile(EMOTIONS, 3)
    activations = rng.normal(size=(len(groups), 4, 7)).astype(np.float32)
    for index, emotion in enumerate(EMOTIONS):
        activations[labels == emotion, :, index] += 2.0
    directions = matched_directions(activations, groups, labels)
    assert directions.shape == (6, 4, 7)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=1e-5)
