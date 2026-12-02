from pathlib import Path

import numpy as np

from starling_composer.models import AudioData
from starling_composer.segmentation import segment_audio


def test_empty_onset_list_falls_back_to_whole_silent_file() -> None:
    audio = AudioData(
        path=Path("silence.wav"),
        samples=np.zeros(44100, dtype=np.float32),
        sample_rate=44100,
    )
    segments = segment_audio(audio, "Onsets", sensitivity=0.0)
    assert len(segments) == 1
    assert len(segments[0].samples) == 44100


def test_speech_phrases_split_on_long_pause() -> None:
    sample_rate = 8000
    samples = np.zeros(sample_rate * 4, dtype=np.float32)
    samples[:sample_rate] = np.sin(np.linspace(0, 400 * np.pi, sample_rate))
    samples[3 * sample_rate :] = np.sin(
        np.linspace(0, 400 * np.pi, sample_rate)
    )
    audio = AudioData(Path("speech.wav"), samples, sample_rate)
    segments = segment_audio(
        audio,
        "Speech phrases",
        sensitivity=0.5,
        min_duration=0.1,
    )
    assert len(segments) >= 2
    assert sum(len(segment.samples) for segment in segments) == len(samples)
    assert max(segment.duration for segment in segments) <= 1.0


def test_speech_subphrases_are_capped_below_one_second() -> None:
    sample_rate = 8000
    samples = np.ones(sample_rate * 3, dtype=np.float32)
    audio = AudioData(Path("speech.wav"), samples, sample_rate)
    segments = segment_audio(
        audio,
        "Speech subphrases",
        sensitivity=0.5,
        min_duration=0.08,
    )
    assert len(segments) >= 3
    assert max(segment.duration for segment in segments) <= 1.0


def test_maximum_length_applies_to_fixed_segmentation() -> None:
    sample_rate = 1000
    audio = AudioData(
        Path("constant.wav"),
        np.ones(sample_rate * 5, dtype=np.float32),
        sample_rate,
    )
    segments = segment_audio(
        audio,
        "Fixed duration",
        min_duration=0.1,
        fixed_duration=2.0,
        max_duration=1.0,
    )
    assert max(segment.duration for segment in segments) <= 1.0
