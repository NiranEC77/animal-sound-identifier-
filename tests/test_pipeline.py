import numpy as np

from animal_id.classifier import _iter_windows
from animal_id.cli import main
from animal_id.pipeline import identify_file
from tests.wavutil import write_sine_wav


class FakeClassifier:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def predict_label_scores(self, waveform: np.ndarray) -> dict[str, float]:
        assert waveform.ndim == 1
        assert waveform.size > 0
        return self.scores


def test_identify_file_uses_injected_classifier(tmp_path):
    path = write_sine_wav(tmp_path / "clip.wav")
    result = identify_file(
        path,
        classifier=FakeClassifier({"Moo": 0.88, "Cattle, bovinae": 0.7, "Speech": 0.01}),
    )
    assert result.animal == "Cow"
    assert result.confidence == 0.88


def test_iter_windows_keeps_short_clips_whole():
    audio = np.zeros(8_000, dtype=np.float32)
    windows = _iter_windows(audio, 16_000, window_seconds=10.0, hop_seconds=5.0)
    assert len(windows) == 1
    assert windows[0].size == 8_000


def test_iter_windows_covers_the_tail():
    audio = np.arange(25_000, dtype=np.float32)
    windows = _iter_windows(audio, 1_000, window_seconds=10.0, hop_seconds=5.0)
    assert windows[0].size == 10_000
    assert windows[-1][-1] == audio[-1]


def test_cli_list_animals(capsys):
    assert main(["--list-animals"]) == 0
    out = capsys.readouterr().out
    assert "Dog" in out
    assert "Frog" in out


def test_cli_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "missing.wav")]) == 2
    err = capsys.readouterr().err
    assert "File not found" in err
