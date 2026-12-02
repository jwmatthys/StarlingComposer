from collections.abc import Iterable

import librosa
import numpy as np

from .models import Segment

FEATURE_NAMES = (
    "RMS energy",
    "Zero-crossing rate",
    "Spectral centroid",
    "Spectral bandwidth",
    "Spectral rolloff",
    "Spectral contrast",
    "MFCC",
    "Chroma",
    "Tempo proxy",
)

FEATURE_DESCRIPTIONS = {
    "RMS energy": (
        "Average signal energy. Higher values generally indicate louder or more powerful "
        "segments."
    ),
    "Zero-crossing rate": (
        "How often the waveform crosses zero. It is useful for distinguishing noisy or "
        "bright sounds from smooth, tonal sounds."
    ),
    "Spectral centroid": (
        "The frequency center of gravity. Higher values indicate a brighter or more "
        "treble-heavy sound."
    ),
    "Spectral bandwidth": (
        "The spread of energy around the spectral centroid. Higher values indicate a broader "
        "frequency distribution."
    ),
    "Spectral rolloff": (
        "The frequency below which most spectral energy lies. It tracks the upper edge of a "
        "segment's brightness."
    ),
    "Spectral contrast": (
        "The difference between peaks and valleys across several frequency bands. It helps "
        "distinguish harmonic texture, noise, and timbral shape."
    ),
    "MFCC": (
        "A compact spectral-envelope representation modeled on human hearing. It is useful "
        "for finding segments with similar timbre."
    ),
    "Chroma": (
        "The distribution of musical pitch classes from C through B, independent of octave. "
        "It is useful for harmonic and tonal similarity."
    ),
    "Tempo proxy": (
        "A short-segment measure of onset-envelope activity. It gives a rough indication of "
        "rhythmic density rather than an exact tempo."
    ),
}


def extract_features(segments: Iterable[Segment], selected: Iterable[str]) -> list[Segment]:
    selected_names = tuple(selected)
    unknown = set(selected_names) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(sorted(unknown))}")
    for segment in segments:
        segment.features = {
            name: np.asarray(_extract_one(segment, name), dtype=np.float32)
            for name in selected_names
        }
    return list(segments)


def feature_vector(segment: Segment, selected: Iterable[str]) -> np.ndarray:
    values = [np.ravel(segment.features[name]) for name in selected]
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def feature_matrix(segments: Iterable[Segment], selected: Iterable[str]) -> np.ndarray:
    vectors = [feature_vector(segment, selected) for segment in segments]
    if not vectors or not vectors[0].size:
        raise ValueError("At least one extracted feature is required")
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise ValueError("Segments do not share a consistent feature shape")
    return np.vstack(vectors)


def _extract_one(segment: Segment, name: str) -> np.ndarray:
    samples = segment.samples
    sr = segment.sample_rate
    if samples.size < 2:
        samples = np.pad(samples, (0, 2 - samples.size))
    if name == "RMS energy":
        return [np.mean(librosa.feature.rms(y=samples))]
    if name == "Zero-crossing rate":
        return [np.mean(librosa.feature.zero_crossing_rate(samples))]
    if name == "Spectral centroid":
        return [np.mean(librosa.feature.spectral_centroid(y=samples, sr=sr))]
    if name == "Spectral bandwidth":
        return [np.mean(librosa.feature.spectral_bandwidth(y=samples, sr=sr))]
    if name == "Spectral rolloff":
        return [np.mean(librosa.feature.spectral_rolloff(y=samples, sr=sr))]
    if name == "Spectral contrast":
        return np.mean(librosa.feature.spectral_contrast(y=samples, sr=sr), axis=1)
    if name == "MFCC":
        return np.mean(librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=13), axis=1)
    if name == "Chroma":
        return np.mean(librosa.feature.chroma_stft(y=samples, sr=sr), axis=1)
    if name == "Tempo proxy":
        onset_env = librosa.onset.onset_strength(y=samples, sr=sr)
        return [float(np.mean(np.diff(onset_env, prepend=onset_env[0]) > 0))]
    raise ValueError(f"Unknown feature: {name}")
