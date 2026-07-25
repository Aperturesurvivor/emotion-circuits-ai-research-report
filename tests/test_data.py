from __future__ import annotations

from emotion_scale.data import contains_exact_emotion_form, normalize_text


def test_normalize_text() -> None:
    assert normalize_text("  a\n  small\tstory ") == "a small story"
    assert normalize_text(None) == ""


def test_exact_emotion_word_boundaries() -> None:
    assert contains_exact_emotion_form("I was suddenly afraid.", "fear")
    assert contains_exact_emotion_form("This made me joyful.", "happiness")
    assert not contains_exact_emotion_form("The fairground opened.", "fear")
    assert not contains_exact_emotion_form("The story implied a threat.", "fear")
