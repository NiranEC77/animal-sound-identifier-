"""End-to-end identify(path) used by the CLI and the web UI."""

from __future__ import annotations

from pathlib import Path

from animal_id.audio import load_audio
from animal_id.identify import (
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_K,
    Identification,
    identify_from_scores,
)

_classifier = None


def get_classifier(model_id: str | None = None, device: str | None = None):
    global _classifier
    from animal_id.classifier import DEFAULT_MODEL_ID, AudioSetClassifier

    if _classifier is None or (
        model_id and _classifier.model_id != model_id
    ):
        _classifier = AudioSetClassifier(
            model_id=model_id or DEFAULT_MODEL_ID,
            device=device,
        )
    return _classifier


def identify_file(
    path: str | Path,
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
    model_id: str | None = None,
    device: str | None = None,
    classifier=None,
) -> Identification:
    waveform = load_audio(path)
    model = classifier or get_classifier(model_id=model_id, device=device)
    scores = model.predict_label_scores(waveform)
    return identify_from_scores(scores, top_k=top_k, threshold=threshold)
