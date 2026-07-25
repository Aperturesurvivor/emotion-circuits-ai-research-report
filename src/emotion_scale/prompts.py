"""Prompt construction with constant label content across examples."""

from __future__ import annotations

from .constants import EMOTIONS


def emotion_classification_messages(text: str) -> list[dict[str, str]]:
    labels = ", ".join(EMOTIONS)
    return [
        {
            "role": "system",
            "content": (
                "Classify the emotion implied by the situation. "
                f"Choose exactly one label from: {labels}. "
                "Reply with only the label."
            ),
        },
        {"role": "user", "content": f"Situation: {text}\nAnswer:"},
    ]
