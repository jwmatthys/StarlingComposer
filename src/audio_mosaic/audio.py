from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .models import AudioData

DEFAULT_SAMPLE_RATE = 44_100


def load_audio(path: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> AudioData:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {source}")
    samples, loaded_rate = librosa.load(source, sr=sample_rate, mono=True)
    if samples.size == 0:
        raise ValueError(f"Audio file contains no samples: {source}")
    return AudioData(source, samples.astype(np.float32), loaded_rate)


def render_audio(samples: np.ndarray, sample_rate: int, path: str | Path) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(output), initial=0.0))
    if peak > 0.999:
        output = output / peak * 0.999
    sf.write(destination, output, sample_rate, subtype="PCM_16")
    return destination
