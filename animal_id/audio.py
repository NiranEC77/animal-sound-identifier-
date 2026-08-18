"""Load any common audio file as mono float32 at 16 kHz."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        waveform, sr = _read_soundfile(path)
    except Exception:
        try:
            waveform, sr = _read_wav_stdlib(path)
        except Exception:
            waveform, sr = _read_ffmpeg(path, target_sr=target_sr)
            return _peak_normalize(waveform.astype(np.float32, copy=False))

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=-1)
    if sr != target_sr:
        waveform = _resample_linear(waveform, sr, target_sr)
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    return _peak_normalize(waveform)


def _read_soundfile(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), always_2d=False)
    return np.asarray(audio, dtype=np.float32), int(sr)


def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        sr = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())

    if width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


def _read_ffmpeg(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Could not decode {path.name}. Install ffmpeg, or convert the file to WAV."
        )
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path}: {detail}")
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    return audio, target_sr


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or audio.size == 0:
        return audio
    duration = audio.size / orig_sr
    target_length = max(1, int(round(duration * target_sr)))
    old_times = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    new_times = np.linspace(0.0, duration, num=target_length, endpoint=False)
    return np.interp(new_times, old_times, audio).astype(np.float32)


def _peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    max_abs = float(np.max(np.abs(audio))) if audio.size else 0.0
    if max_abs < 1e-8:
        return audio
    if max_abs > 1.0 or max_abs < 0.05:
        audio = audio * (peak / max_abs)
    return audio.astype(np.float32, copy=False)
