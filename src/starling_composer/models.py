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
    event_durations: tuple[float, ...] | None = None

    @property
    def duration(self) -> float:
        if self.event_durations is not None:
            return sum(self.event_durations)
        overlap = self.crossfade_ms / 1000
        duration = sum(segment.duration for segment in self.segments)
        for previous, current in zip(
            self.segments[:-1], self.segments[1:], strict=False
        ):
            duration -= min(overlap, previous.duration, current.duration)
        return duration
