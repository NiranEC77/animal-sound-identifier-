"""AudioSet AST wrapper. First run downloads ~350 MB from Hugging Face."""

from __future__ import annotations

import numpy as np

from animal_id.audio import SAMPLE_RATE

DEFAULT_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
WINDOW_SECONDS = 10.0
HOP_SECONDS = 5.0


class AudioSetClassifier:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model_id = model_id
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = ASTForAudioClassification.from_pretrained(model_id)
        self.model.to(device)
        self.model.eval()
        self.id2label = {
            int(index): label for index, label in self.model.config.id2label.items()
        }

    def predict_label_scores(self, waveform: np.ndarray) -> dict[str, float]:
        import torch

        windows = _iter_windows(waveform, SAMPLE_RATE, WINDOW_SECONDS, HOP_SECONDS)
        inputs = self.feature_extractor(
            list(windows),
            sampling_rate=SAMPLE_RATE,
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            # AudioSet is multi-label: sigmoid, then max across time windows.
            probs = torch.sigmoid(logits).max(dim=0).values.cpu().numpy()
        return {self.id2label[index]: float(probs[index]) for index in range(len(probs))}


def _iter_windows(
    waveform: np.ndarray,
    sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
) -> list[np.ndarray]:
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    window = int(window_seconds * sample_rate)
    hop = max(1, int(hop_seconds * sample_rate))
    if audio.size <= window:
        return [audio]
    starts = list(range(0, audio.size - window + 1, hop))
    last_start = audio.size - window
    if starts[-1] != last_start:
        starts.append(last_start)
    return [audio[start : start + window] for start in starts]
