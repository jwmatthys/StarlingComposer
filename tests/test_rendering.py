import json
from pathlib import Path

import numpy as np
import pytest

from starling_composer.algorithms import compose
from starling_composer.models import Composition, Segment
from starling_composer.rendering import export_composition, synthesize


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


def test_manifest_keeps_legacy_identifier_usable_for_composition(tmp_path: Path) -> None:
    segments = [
        Segment(i, 0, 100, np.full(100, i / 10), 1000, Path("source.wav"),
                {"Level": np.asarray([i])})
        for i in range(3)
    ]
    composition = compose(segments, "Section Shuffle", ["Level"], seed=3)
    output = export_composition(composition, tmp_path / "output.wav")
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["algorithm"] == "Cluster then shuffle"
    restored = compose(segments, manifest["algorithm"], ["Level"], seed=manifest["seed"])
    assert [segment.index for segment in restored.segments] == [
        segment.index for segment in composition.segments
    ]


@pytest.mark.parametrize("crossfade_ms", [0, 200])
def test_target_resynthesis_follows_target_with_whole_source_segments(crossfade_ms: int) -> None:
    source = [
        Segment(i, 0, length, np.full(length, value), 100, Path("source.wav"),
                {"Level": np.asarray([value])})
        for i, (length, value) in enumerate(((30, 0.1), (70, 0.8)))
    ]
    target = [
        Segment(i, start, end, np.zeros(end - start), 100, Path("target.wav"),
                {"Level": np.asarray([value])})
        for i, (start, end, value) in enumerate(((0, 100, 0.1), (100, 250, 0.8),
                                                  (250, 300, 0.1)))
    ]
    composition = compose(source, "Target-audio concatenative resynthesis", ["Level"],
                          target_segments=target, crossfade_ms=crossfade_ms)
    samples, rate = synthesize(composition, crossfade_ms)
    assert rate == 100
    assert len(samples) >= 300
    assert composition.duration == pytest.approx(len(samples) / rate)
    assert np.allclose(samples[20:40], 0.1)
    assert np.allclose(samples[160:200], 0.8)
    assert np.allclose(samples[285:295], 0.1)
    assert all(
        any(segment is candidate for candidate in source) for segment in composition.segments
    )


@pytest.mark.parametrize("duration", [1.25, 4.25])
def test_target_resynthesis_explicit_duration_cycles_target_using_whole_segments(
    duration: float,
) -> None:
    source = [
        Segment(i, 0, 50, np.full(50, value), 100, Path("source.wav"),
                {"Level": np.asarray([value])})
        for i, value in enumerate((0.1, 0.8))
    ]
    target = [
        Segment(i, i * 100, (i + 1) * 100, np.zeros(100), 100, Path("target.wav"),
                {"Level": np.asarray([value])})
        for i, value in enumerate((0.1, 0.8))
    ]
    composition = compose(source, "Target-audio concatenative resynthesis", ["Level"],
                          target_segments=target, target_duration=duration, crossfade_ms=0)
    samples, _ = synthesize(composition, 0)
    assert len(samples) == (150 if duration == 1.25 else 450)
    assert composition.duration == pytest.approx(len(samples) / 100)
    assert np.allclose(samples[:100], 0.1)
    assert np.allclose(samples[100:125], 0.8)
    if duration > 2:
        assert np.allclose(samples[200:300], 0.1)


def test_target_resynthesis_crossfades_complete_source_segments() -> None:
    source = [
        Segment(i, 0, 100, np.full(100, i, dtype=np.float32), 100, Path("source.wav"),
                {"Level": np.asarray([i])})
        for i in range(2)
    ]
    target = [
        Segment(i, i * 80, (i + 1) * 80, np.zeros(80), 100, Path("target.wav"),
                {"Level": np.asarray([i])})
        for i in range(2)
    ]
    composition = compose(source, "Target Audio Imitation", ["Level"],
                          target_segments=target, crossfade_ms=200)
    samples, _ = synthesize(composition, 200)
    assert [segment.index for segment in composition.segments] == [0, 1]
    assert len(samples) == 180
    np.testing.assert_allclose(samples[80:100], np.arange(20) / 20)
    assert np.allclose(samples[100:], 1)


def test_target_resynthesis_uses_actual_start_when_crossfade_is_limited() -> None:
    source = [
        Segment(i, 0, length, np.full(length, value), 100, Path("source.wav"),
                {"Level": np.asarray([value])})
        for i, (length, value) in enumerate(((100, 0), (10, 1)))
    ]
    target = [
        Segment(i, start, end, np.zeros(end - start), 100, Path("target.wav"),
                {"Level": np.asarray([value])})
        for i, (start, end, value) in enumerate(((0, 80, 0), (80, 200, 1)))
    ]
    composition = compose(source, "Target Audio Imitation", ["Level"],
                          target_segments=target, crossfade_ms=300)
    assert [segment.index for segment in composition.segments[:2]] == [0, 1]
    assert composition.duration >= 2
    samples, rate = synthesize(composition, 300)
    assert len(samples) == round(composition.duration * rate)


def test_target_resynthesis_preserves_source_sample_sequence() -> None:
    source_samples = np.linspace(0.1, 0.9, 60, dtype=np.float32)
    source = [
        Segment(0, 0, 60, source_samples, 100, Path("source.wav"),
                {"Level": np.asarray([0])})
    ]
    target = [
        Segment(0, 0, 100, np.zeros(100), 100, Path("target.wav"),
                {"Level": np.asarray([0])})
    ]
    composition = compose(source, "Target Audio Imitation", ["Level"],
                          target_segments=target, crossfade_ms=0)
    samples, _ = synthesize(composition, 0)
    np.testing.assert_array_equal(samples, np.tile(source_samples, 2))
