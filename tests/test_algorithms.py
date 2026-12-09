from pathlib import Path

import numpy as np
import pytest

from starling_composer import algorithms
from starling_composer.algorithms import ALGORITHMS, compose
from starling_composer.models import Segment
from starling_composer.ui.main_window import parse_duration


def make_segments(count: int = 8) -> list[Segment]:
    segments = []
    for index in range(count):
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


@pytest.mark.parametrize(("identifier", "label"), algorithms.ALGORITHM_LABELS.items())
def test_display_names_and_legacy_identifiers_produce_same_composition(
    identifier: str, label: str
) -> None:
    source = make_segments()
    options = {
        "seed": 7,
        "target_segments": list(reversed(source)),
        "target_duration": 5.0,
    }
    legacy = compose(source, identifier, ["Level"], **options)
    renamed = compose(source, label, ["Level"], **options)
    assert renamed.algorithm == identifier
    assert [segment.index for segment in renamed.segments] == [
        segment.index for segment in legacy.segments
    ]
    assert renamed.event_durations == legacy.event_durations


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


@pytest.mark.parametrize("algorithm", ["Markov transition", "Cluster then shuffle"])
def test_cluster_range_selects_seeded_inclusive_count(
    algorithm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = []
    original = algorithms._kmeans

    def record_count(matrix: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        counts.append(count)
        return original(matrix, count, rng)

    monkeypatch.setattr(algorithms, "_kmeans", record_count)
    segments = make_segments(12)
    for seed in range(20):
        compose(segments, algorithm, ["Level"], seed=seed, clusters=(3, 5))
    assert set(counts) == {3, 4, 5}
    first_count = counts[0]
    first = compose(segments, algorithm, ["Level"], seed=0, clusters=(3, 5))
    assert counts[-1] == first_count
    second = compose(segments, algorithm, ["Level"], seed=0, clusters=(3, 5))
    assert first.segments == second.segments
    fixed = compose(segments, algorithm, ["Level"], seed=2, clusters=4)
    collapsed = compose(segments, algorithm, ["Level"], seed=2, clusters=(4, 4))
    assert fixed.segments == collapsed.segments


@pytest.mark.parametrize("bounds", [(0, 3), (5, 3)])
def test_invalid_cluster_range_is_rejected(bounds: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="Cluster range"):
        compose(make_segments(), "Markov transition", ["Level"], clusters=bounds)


def test_similarity_clump_walk_samples_local_regions_of_feature_path() -> None:
    segments = make_segments(256)
    values = np.concatenate(([0], np.random.default_rng(42).permutation(np.arange(1, 256))))
    for segment, value in zip(segments, values, strict=True):
        segment.features["Level"] = np.asarray([value], dtype=np.float32)
        segment.features["Other"] = np.asarray([segment.index], dtype=np.float32)

    first = compose(segments, "Similarity clump walk", ["Level"], seed=12)
    repeat = compose(segments, "Similarity clump walk", ["Level"], seed=12)
    different_seed = compose(segments, "Similarity clump walk", ["Level"], seed=13)
    different_feature = compose(segments, "Similarity clump walk", ["Other"], seed=12)
    order = [segment.index for segment in first.segments]
    feature_steps = np.abs(np.diff(values[order]))
    source_steps = np.abs(np.diff(order))

    assert order == [segment.index for segment in repeat.segments]
    assert order != [segment.index for segment in different_seed.segments]
    assert order != [segment.index for segment in different_feature.segments]
    assert len(order) == len(segments)
    assert len(set(order)) < len(order)
    assert np.count_nonzero(feature_steps <= 30) > len(feature_steps) * 0.75
    assert np.count_nonzero(source_steps <= 30) < len(source_steps) * 0.5
    assert max(feature_steps) > 30


def test_similarity_clump_walk_handles_small_sources_and_target_duration() -> None:
    single = make_segments(1)
    assert compose(single, "Similarity clump walk", ["Level"]).segments == tuple(single)
    composition = compose(
        single, "Similarity clump walk", ["Level"], target_duration=5, crossfade_ms=0
    )
    assert composition.segments == tuple(single * 5)
    assert composition.duration == 5


def test_levy_flight_is_seeded_and_has_short_steps_and_long_jumps() -> None:
    segments = make_segments(600)
    values = np.random.default_rng(42).permutation(len(segments))
    for segment, value in zip(segments, values, strict=True):
        segment.features["Level"] = np.asarray([value], dtype=np.float32)
    first = compose(segments, "Lévy flight", ["Level"], seed=12)
    second = compose(segments, "Lévy flight", ["Level"], seed=12)
    different = compose(segments, "Lévy flight", ["Level"], seed=13)
    order = [segment.index for segment in first.segments]

    assert order == [segment.index for segment in second.segments]
    assert order != [segment.index for segment in different.segments]
    assert sorted(order) == list(range(len(segments)))

    remaining = set(order[1:])
    ranks = []
    for current, selected in zip(order, order[1:], strict=False):
        distances = np.abs(values[list(remaining)] - values[current])
        selected_distance = abs(values[selected] - values[current])
        ranks.append(1 + np.count_nonzero(distances < selected_distance))
        remaining.remove(selected)
    assert sum(rank == 1 for rank in ranks) > len(ranks) * 0.5
    assert sum(rank >= 5 for rank in ranks) > len(ranks) * 0.05
    assert max(ranks) >= 20


def test_levy_flight_uses_selected_features() -> None:
    segments = make_segments(30)
    values = np.random.default_rng(8).permutation(len(segments))
    for segment, value in zip(segments, values, strict=True):
        segment.features["Other"] = np.asarray([value], dtype=np.float32)
        segment.features["Flat"] = np.asarray([0], dtype=np.float32)
    by_level = compose(segments, "Lévy flight", ["Level"], seed=3)
    by_other = compose(segments, "Lévy flight", ["Other"], seed=3)
    combined = compose(segments, "Lévy flight", ["Flat", "Other"], seed=3)
    assert [segment.index for segment in by_level.segments] != [
        segment.index for segment in by_other.segments
    ]
    assert combined.segments == by_other.segments


def test_levy_flight_handles_small_sources_and_target_duration() -> None:
    single = make_segments(1)
    assert compose(single, "Lévy flight", ["Level"]).segments == tuple(single)
    two = make_segments(2)
    composition = compose(
        two, "Lévy flight", ["Level"], seed=4, target_duration=5, crossfade_ms=0
    )
    order = [segment.index for segment in composition.segments]
    assert len(order) == 5
    assert all(a != b for a, b in zip(order, order[1:], strict=False))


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


def test_similarity_mashup_replaces_each_source_with_its_nearest_other_segment() -> None:
    segments = make_segments(4)
    for segment, value, other in zip(
        segments, (0, 1, 1.1, 10), (0, 3, 10, 10.1), strict=True
    ):
        segment.features["Level"] = np.asarray([value])
        segment.features["Other"] = np.asarray([other])
    composition = compose(segments, "Similarity mashup", ["Level"], seed=99)
    order = [segment.index for segment in composition.segments]
    assert order == [1, 2, 1, 2]
    for source, match in enumerate(order):
        assert match != source
        source_value = segments[source].features["Level"][0]
        match_distance = abs(segments[match].features["Level"][0] - source_value)
        assert all(
            match_distance <= abs(segment.features["Level"][0] - source_value)
            for index, segment in enumerate(segments)
            if index != source
        )
    by_other = compose(segments, "Similarity mashup", ["Other"])
    assert [segment.index for segment in by_other.segments] == [1, 0, 3, 2]


def test_similarity_mashup_handles_single_segment() -> None:
    segments = make_segments(1)
    composition = compose(segments, "Similarity mashup", ["Level"])
    assert composition.segments == tuple(segments)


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


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("target_duration", [None, 12.0])
def test_rms_limit_applies_to_all_algorithms_and_repetitions(
    algorithm: str, target_duration: float | None
) -> None:
    segments = make_segments(4)
    for segment, rms in zip(segments, (0.1, 0.15, 0.4, 0.7), strict=True):
        segment.features["RMS energy"] = np.asarray([rms])
    composition = compose(
        segments,
        algorithm,
        ["Level"],
        seed=7,
        target_segments=segments if "Target" in algorithm else None,
        target_duration=target_duration,
        crossfade_ms=0,
        limit_rms_jumps=True,
    )
    if target_duration is not None:
        assert composition.duration == target_duration
    for previous, current in zip(composition.segments, composition.segments[1:], strict=False):
        a = previous.features["RMS energy"][0]
        b = current.features["RMS energy"][0]
        assert max(a, b) <= min(a, b) * 10 ** (6 / 20)


def test_rms_limit_uses_compatible_alternatives_and_repeats_when_isolated() -> None:
    segments = make_segments(3)
    for segment, rms in zip(segments, (0.1, 0.15, 0.8), strict=True):
        segment.features["RMS energy"] = np.asarray([rms])
    composition = compose(segments, "Feature sort", ["Level"], limit_rms_jumps=True)
    assert [segment.index for segment in composition.segments] == [0, 1, 0]
    segments[1].features["RMS energy"] = np.asarray([0.8])
    composition = compose(segments, "Feature sort", ["Level"], limit_rms_jumps=True)
    assert [segment.index for segment in composition.segments] == [0, 0, 0]
    assert [segment.index for segment in compose(segments, "Feature sort", ["Level"]).segments] == [
        0, 1, 2
    ]


def test_rms_limit_handles_silence_and_exact_threshold() -> None:
    segments = make_segments(4)
    for segment, rms in zip(segments, (0.0, 0.0, 0.1, 0.1 * 10 ** (6 / 20)), strict=True):
        segment.features["RMS energy"] = np.asarray([rms])
    silent = compose(segments, "Feature sort", ["Level"], limit_rms_jumps=True)
    assert [segment.index for segment in silent.segments] == [0, 1, 0, 1]
    loud = compose(segments[2:], "Feature sort", ["Level"], limit_rms_jumps=True)
    assert [segment.index for segment in loud.segments] == [2, 3]
    segments[3].features["RMS energy"] = np.asarray([0.2])
    loud = compose(segments[2:], "Feature sort", ["Level"], limit_rms_jumps=True)
    assert [segment.index for segment in loud.segments] == [2, 2]


def test_rms_limit_rechecks_loop_and_fits_using_replacement_duration() -> None:
    segments = make_segments(3)
    for segment, rms, length in zip(segments, (0.1, 0.18, 0.32), (100, 200, 300), strict=True):
        segment.features["RMS energy"] = np.asarray([rms])
        segment.samples = np.zeros(length)
    composition = compose(
        segments,
        "Feature sort",
        ["Level"],
        target_duration=10.0,
        crossfade_ms=0,
        limit_rms_jumps=True,
    )
    assert [segment.index for segment in composition.segments] == [0, 1, 2, 1, 1]
    assert composition.duration == 10.0


@pytest.mark.parametrize("rms", [None, np.asarray([]), np.asarray([-1]), np.asarray([np.nan])])
def test_rms_limit_rejects_missing_or_invalid_analysis(rms: np.ndarray | None) -> None:
    segments = make_segments(2)
    segments[0].features["RMS energy"] = np.asarray([0.1])
    if rms is not None:
        segments[1].features["RMS energy"] = rms
    with pytest.raises(ValueError, match="RMS energy"):
        compose(segments, "Feature sort", ["Level"], limit_rms_jumps=True)
