import math
import struct
import wave
from pathlib import Path


def write_sine_wav(path: Path, sr: int = 16_000, seconds: float = 0.25, freq: float = 440.0) -> Path:
    n_frames = int(sr * seconds)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        frames = bytearray()
        for index in range(n_frames):
            sample = int(32767 * 0.2 * math.sin(2 * math.pi * freq * index / sr))
            frames.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(frames))
    return path
