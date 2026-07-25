"""Shared constants for the preregistered pilot."""

from __future__ import annotations

SEED = 20260725
EMOTIONS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise")
ENVENT_LABEL_MAP = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happiness",
    "sadness": "sadness",
    "surprise": "surprise",
}
# This is intentionally narrow for the confirmatory exact-word exclusion.
# Broader synonym filtering is a robustness analysis.
EXACT_EMOTION_FORMS = {
    "anger": ("anger", "angry", "angrily"),
    "disgust": ("disgust", "disgusted", "disgusting"),
    "fear": ("fear", "feared", "fearful", "afraid"),
    "happiness": ("happy", "happiness", "happily", "joy", "joyful"),
    "sadness": ("sad", "sadness", "sadly"),
    "surprise": ("surprise", "surprised", "surprising"),
}
