from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AudioData:
    path: Path
    samples: np.ndarray
    sample_rate: int

    @property
    def duration(self) -> float:
        return float(len(self.samples) / self.sample_rate)


@dataclass
class Segment:
    index: int
    start_sample: int
    end_sample: int
    samples: np.ndarray
    sample_rate: int
    source: Path
    features: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def start_time(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class Composition:
    segments: tuple[Segment, ...]
    seed: int
    algorithm: str
    crossfade_ms: float = 0.0
    target_timed: bool = False

    @property
    def duration(self) -> float:
        if self.target_timed and self.segments:
            sample_rate = self.segments[0].sample_rate
            overlap = max(0, round(self.crossfade_ms * sample_rate / 1000))
            samples = sum(len(segment.samples) for segment in self.segments)
            for previous, current in zip(self.segments[:-1], self.segments[1:], strict=False):
                samples -= crossfade_length(len(previous.samples), len(current.samples), overlap)
            return samples / sample_rate
        overlap = self.crossfade_ms / 1000
        duration = sum(segment.duration for segment in self.segments)
        for previous, current in zip(
            self.segments[:-1], self.segments[1:], strict=False
        ):
            duration -= min(overlap, previous.duration, current.duration)
        return duration


def crossfade_length(previous: int, current: int, overlap: int) -> int:
    return min(overlap, max(0, previous - 1), max(0, current - 1))
