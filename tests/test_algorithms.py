from pathlib import Path

import numpy as np

from audio_mosaic.algorithms import ALGORITHMS, compose
from audio_mosaic.models import Segment
from audio_mosaic.ui.main_window import parse_duration


def make_segments() -> list[Segment]:
    segments = []
    for index in range(8):
        samples = np.full(100, index, dtype=np.float32)
        segments.append(
            Segment(
                index=index,
                start_sample=index * 100,
                end_sample=(index + 1) * 100,
                samples=samples,
                sample_rate=100,
                source=Path("source.wav"),
                features={"Level": np.asarray([index], dtype=np.float32)},
            )
        )
    return segments


def test_all_algorithms_produce_a_valid_composition() -> None:
    source = make_segments()
    target = list(reversed(source))
    for algorithm in ALGORITHMS:
        composition = compose(
            source,
            algorithm,
            ["Level"],
            seed=7,
            target_segments=target if "Target" in algorithm else None,
        )
        assert composition.segments
        assert {segment.index for segment in composition.segments} <= {
            segment.index for segment in source
        }


def test_feature_sort_respects_reverse() -> None:
    segments = make_segments()
    ascending = compose(segments, "Feature sort", ["Level"])
    descending = compose(segments, "Feature sort", ["Level"], reverse=True)
    assert [segment.index for segment in ascending.segments] == list(range(8))
    assert [segment.index for segment in descending.segments] == list(reversed(range(8)))


def test_seeded_random_algorithm_is_reproducible() -> None:
    segments = make_segments()
    first = compose(segments, "Random with constraints", ["Level"], seed=12)
    second = compose(segments, "Random with constraints", ["Level"], seed=12)
    assert [segment.index for segment in first.segments] == [
        segment.index for segment in second.segments
    ]


def test_composition_approximates_requested_duration() -> None:
    segments = make_segments()
    composition = compose(
        segments,
        "Feature sort",
        ["Level"],
        target_duration=3.5,
        crossfade_ms=0,
    )
    assert composition.duration == 4.0
    assert len(composition.segments) == 4


def test_composition_can_extend_past_source_duration() -> None:
    composition = compose(
        make_segments(),
        "Feature sort",
        ["Level"],
        target_duration=11.0,
        crossfade_ms=0,
    )
    assert composition.duration == 11.0


def test_target_duration_accepts_minutes_and_seconds() -> None:
    assert parse_duration("2:30") == 150
    assert parse_duration("") is None


def test_similarity_mashup_pairs_each_source_with_its_nearest_other_segment() -> None:
    segments = make_segments()
    composition = compose(segments, "Similarity mashup", ["Level"], seed=99)
    order = [segment.index for segment in composition.segments]
    assert order[::2] == list(range(len(segments)))
    for source, match in zip(order[::2], order[1::2], strict=True):
        assert match != source
        source_value = segments[source].features["Level"][0]
        match_distance = abs(segments[match].features["Level"][0] - source_value)
        assert all(
            match_distance <= abs(segment.features["Level"][0] - source_value)
            for index, segment in enumerate(segments)
            if index != source
        )


def test_similarity_mashup_ignores_target_audio() -> None:
    source = make_segments()
    normal = compose(source, "Similarity mashup", ["Level"], seed=4)
    with_target = compose(
        source,
        "Similarity mashup",
        ["Level"],
        seed=4,
        target_segments=list(reversed(source)),
    )
    assert normal.segments == with_target.segments
