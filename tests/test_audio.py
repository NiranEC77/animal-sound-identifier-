import numpy as np

from animal_id.audio import load_audio
from tests.wavutil import write_sine_wav


def test_load_wav_is_mono_float32(tmp_path):
    path = write_sine_wav(tmp_path / "beep.wav", sr=16_000, seconds=0.2)
    audio = load_audio(path)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size > 100
    assert float(np.max(np.abs(audio))) > 0


def test_resample_from_44k(tmp_path):
    path = write_sine_wav(tmp_path / "hi.wav", sr=44_100, seconds=0.2)
    audio = load_audio(path, target_sr=16_000)
    assert 3100 < audio.size < 3300


def test_missing_file_raises(tmp_path):
    try:
        load_audio(tmp_path / "nope.wav")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")
