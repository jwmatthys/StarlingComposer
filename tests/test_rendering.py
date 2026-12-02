from pathlib import Path

import numpy as np

from starling_composer.models import Composition, Segment
from starling_composer.rendering import synthesize


def test_crossfade_shortens_output_without_clicking_at_boundary() -> None:
    segments = [
        Segment(
            index=index,
            start_sample=0,
            end_sample=100,
            samples=np.ones(100),
            sample_rate=100,
            source=Path("x.wav"),
        )
        for index in range(2)
    ]
    samples, rate = synthesize(Composition(tuple(segments), 0, "test"), crossfade_ms=500)
    assert rate == 100
    assert len(samples) == 150
    assert np.max(np.abs(samples)) <= 1.0


def test_default_crossfade_is_forty_milliseconds() -> None:
    segments = [
        Segment(
            index=index,
            start_sample=0,
            end_sample=1000,
            samples=np.ones(1000),
            sample_rate=1000,
            source=Path("x.wav"),
        )
        for index in range(2)
    ]
    samples, _ = synthesize(Composition(tuple(segments), 0, "test"))
    assert len(samples) == 1960
