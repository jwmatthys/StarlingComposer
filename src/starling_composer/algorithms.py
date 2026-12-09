from collections import Counter, defaultdict
from collections.abc import Callable
from functools import partial

import numpy as np

from .features import feature_matrix
from .models import Composition, Segment

ALGORITHM_LABELS = {
    "Feature sort": "Feature Gradient",
    "Nearest-neighbor walk": "Random Walk",
    "Similarity clump walk": "Motif Wander",
    "Lévy flight": "Lévy Flight",
    "Markov transition": "Style Imitation",
    "Similarity mashup": "Self-Imitation",
    "Cluster then shuffle": "Section Shuffle",
    "Random with constraints": "Fragmentation",
    "Target-audio concatenative resynthesis": "Target Audio Imitation",
}
ALGORITHMS = tuple(ALGORITHM_LABELS)
ALGORITHM_DESCRIPTIONS = {
    "Feature sort": (
        "Arranges segments from one extreme of a selected feature to the other, "
        "creating a gradual progression."
    ),
    "Nearest-neighbor walk": (
        "Starts from a random segment and repeatedly chooses the most similar unused "
        "segment, creating an evolving sequence."
    ),
    "Similarity clump walk": (
        "Revisits related material before wandering to another region, creating "
        "motivic recurrence. Segments may repeat or be omitted."
    ),
    "Lévy flight": (
        "Moves mostly between similar segments, with occasional larger jumps, "
        "using each source segment once."
    ),
    "Markov transition": (
        "Learns transitions between groups of related material and uses them to "
        "generate a new ordering in the source's style."
    ),
    "Similarity mashup": (
        "Follows the source's sequence, replacing each segment with a similar "
        "different segment from the same recording."
    ),
    "Cluster then shuffle": (
        "Groups related material into sections, then shuffles both the sections "
        "and the segments within them."
    ),
    "Random with constraints": (
        "Reorders material randomly while preferentially avoiding adjacent "
        "segments from the original recording."
    ),
    "Target-audio concatenative resynthesis": (
        "Follows another recording's timing and changing characteristics using "
        "similar segments from the source."
    ),
}
_ALGORITHM_IDS_BY_LABEL = {label: identifier for identifier, label in ALGORITHM_LABELS.items()}


def compose(
    segments: list[Segment],
    algorithm: str,
    features: list[str],
    *,
    seed: int = 0,
    reverse: bool = False,
    target_segments: list[Segment] | None = None,
    clusters: int | tuple[int, int] = 6,
    target_duration: float | None = None,
    crossfade_ms: float = 40.0,
    limit_rms_jumps: bool = False,
) -> Composition:
    algorithm = _ALGORITHM_IDS_BY_LABEL.get(algorithm, algorithm)
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if not segments:
        raise ValueError("No source segments supplied")
    matrix = _standardize(feature_matrix(segments, features))
    target_matrix = None
    if target_segments:
        target_matrix = _standardize_against(
            feature_matrix(target_segments, features), feature_matrix(segments, features)
        )

    if algorithm == "Feature sort":
        primary = feature_matrix(segments, [features[0]])[:, 0]
        order = list(np.argsort(primary)[:: -1 if reverse else 1])
    elif algorithm == "Nearest-neighbor walk":
        order = _nearest_neighbor_walk(matrix, seed)
    elif algorithm == "Similarity clump walk":
        order = _similarity_clump_walk(matrix, seed)
    elif algorithm == "Lévy flight":
        order = _levy_flight_order(matrix, seed)
    elif algorithm == "Markov transition":
        order = _markov_order(matrix, _cluster_count(clusters, seed), seed)
    elif algorithm == "Similarity mashup":
        order = _similarity_mashup_order(matrix)
    elif algorithm == "Cluster then shuffle":
        order = _cluster_shuffle_order(matrix, _cluster_count(clusters, seed), seed)
    elif algorithm == "Random with constraints":
        order = _constrained_random_order(segments, seed)
    else:
        if target_matrix is None:
            raise ValueError("Target resynthesis requires a target audio file")
        order = _closest_order(matrix, target_matrix, allow_reuse=True)
    select_transition = None
    if limit_rms_jumps:
        rms_values = []
        for segment in segments:
            rms = segment.features.get("RMS energy")
            if rms is None or np.size(rms) != 1:
                raise ValueError("RMS energy must be analyzed for every source segment")
            value = float(np.ravel(rms)[0])
            if not np.isfinite(value) or value < 0:
                raise ValueError("RMS energy values must be finite and nonnegative")
            rms_values.append(value)
        rms_array = np.asarray(rms_values)
        select_transition = partial(_limit_rms_transition, rms=rms_array, matrix=matrix)

    if target_duration is not None and target_duration <= 0:
        raise ValueError("Target duration must be positive")
    event_durations = None
    if algorithm == "Target-audio concatenative resynthesis":
        assert target_segments is not None
        durations = [segment.duration for segment in target_segments]
        if any(duration <= 0 for duration in durations):
            raise ValueError("Target segments must have positive durations")
        if target_duration is None:
            event_durations = durations
        else:
            original_order = order
            order = []
            event_durations = []
            elapsed = 0.0
            position = 0
            while elapsed < target_duration:
                index = position % len(original_order)
                duration = min(durations[index], target_duration - elapsed)
                order.append(original_order[index])
                event_durations.append(duration)
                elapsed += duration
                position += 1
        if select_transition is not None:
            constrained = []
            for index in order:
                constrained.append(
                    select_transition(index, constrained[-1] if constrained else None)
                )
            order = constrained
    elif target_duration is not None:
        order = _fit_order_to_duration(
            order, segments, target_duration, crossfade_ms, select_transition
        )
    elif select_transition is not None:
        constrained: list[int] = []
        for index in order:
            constrained.append(select_transition(index, constrained[-1] if constrained else None))
        order = constrained
    return Composition(
        tuple(segments[index] for index in order),
        seed,
        algorithm,
        crossfade_ms,
        tuple(event_durations) if event_durations is not None else None,
    )


def _cluster_count(clusters: int | tuple[int, int], seed: int) -> int:
    if isinstance(clusters, int):
        return clusters
    lower, upper = clusters
    if lower < 1 or lower > upper:
        raise ValueError("Cluster range must be positive and ordered")
    if lower == upper:
        return lower
    return int(np.random.default_rng(seed).integers(lower, upper + 1))


def _fit_order_to_duration(
    order: list[int],
    segments: list[Segment],
    target_duration: float,
    crossfade_ms: float,
    select_transition: Callable[[int, int | None], int] | None = None,
) -> list[int]:
    if not order:
        return order
    overlap = crossfade_ms / 1000
    fitted: list[int] = []
    duration = 0.0
    position = 0
    while duration < target_duration:
        index = order[position % len(order)]
        if select_transition is not None:
            index = select_transition(index, fitted[-1] if fitted else None)
        addition = segments[index].duration
        if fitted:
            addition -= min(
                overlap,
                segments[index].duration,
                segments[fitted[-1]].duration,
            )
        next_duration = duration + addition
        if fitted and abs(next_duration - target_duration) > abs(
            duration - target_duration
        ):
            break
        fitted.append(index)
        duration = next_duration
        position += 1
        if position > len(order) * 10_000:
            raise ValueError("Target duration cannot be reached with these segments")
    return fitted


def _limit_rms_transition(
    index: int, previous: int | None, rms: np.ndarray, matrix: np.ndarray
) -> int:
    if previous is None:
        return index
    ratio = 10 ** (6 / 20)
    compatible = (rms <= rms[previous] * ratio) & (rms * ratio >= rms[previous])
    if compatible[index]:
        return index
    compatible[previous] = False
    candidates = np.flatnonzero(compatible)
    if not len(candidates):
        return previous
    distances = np.linalg.norm(matrix[candidates] - matrix[index], axis=1)
    return int(candidates[np.argmin(distances)])


def _standardize(matrix: np.ndarray) -> np.ndarray:
    scale = np.nanstd(matrix, axis=0)
    scale[scale < 1e-9] = 1.0
    result = (matrix - np.nanmean(matrix, axis=0)) / scale
    return np.nan_to_num(result)


def _standardize_against(matrix: np.ndarray, reference: np.ndarray) -> np.ndarray:
    scale = np.nanstd(reference, axis=0)
    scale[scale < 1e-9] = 1.0
    return np.nan_to_num((matrix - np.nanmean(reference, axis=0)) / scale)


def _nearest_neighbor_walk(matrix: np.ndarray, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return _nearest_neighbor_path(matrix, int(rng.integers(len(matrix))))


def _nearest_neighbor_path(matrix: np.ndarray, current: int) -> list[int]:
    remaining = set(range(len(matrix)))
    order = [current]
    remaining.remove(current)
    while remaining:
        candidates = np.fromiter(sorted(remaining), dtype=int)
        distances = np.linalg.norm(matrix[candidates] - matrix[current], axis=1)
        current = int(candidates[int(np.argmin(distances))])
        order.append(current)
        remaining.remove(current)
    return order


def _similarity_clump_walk(matrix: np.ndarray, seed: int) -> list[int]:
    path = _nearest_neighbor_path(matrix, 0)
    rng = np.random.default_rng(seed)
    order: list[int] = []
    while len(order) < len(path):
        start = int(rng.integers(len(path)))
        span = int(rng.integers(13, 26))
        anchors = [start]
        for _ in range(int(rng.integers(1, 4))):
            anchors.append(start + int(rng.integers(span)))
        width = int(rng.integers(1, 7))
        groups = 0
        # Redraw the stopping threshold for each group and each selection.
        while groups < rng.integers(1, 7):
            selections = 0
            while selections < rng.integers(1, 7):
                anchor = int(rng.choice(anchors))
                position = min(anchor + int(rng.integers(width + 1)), len(path) - 1)
                order.append(path[position])
                if len(order) == len(path):
                    return order
                selections += 1
            groups += 1
    return order


def _levy_flight_order(matrix: np.ndarray, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    remaining = set(range(len(matrix)))
    current = int(rng.integers(len(matrix)))
    order = [current]
    remaining.remove(current)
    ranks = np.arange(1, len(matrix), dtype=float)
    cumulative = np.cumsum(1.0 / ranks**2)
    while remaining:
        candidates = np.fromiter(sorted(remaining), dtype=int)
        distances = np.linalg.norm(matrix[candidates] - matrix[current], axis=1)
        ranked = np.argsort(distances, kind="stable")
        rank = int(np.searchsorted(cumulative, rng.random() * cumulative[len(candidates) - 1]))
        current = int(candidates[ranked[min(rank, len(candidates) - 1)]])
        order.append(current)
        remaining.remove(current)
    return order


def _similarity_mashup_order(matrix: np.ndarray) -> list[int]:
    if len(matrix) == 1:
        return [0]
    order: list[int] = []
    for index, vector in enumerate(matrix):
        distances = np.linalg.norm(matrix - vector, axis=1)
        distances[index] = np.inf
        order.append(int(np.argmin(distances)))
    return order


def _closest_order(
    source: np.ndarray, target: np.ndarray, *, allow_reuse: bool
) -> list[int]:
    order: list[int] = []
    for target_vector in target:
        distances = np.linalg.norm(source - target_vector, axis=1)
        if not allow_reuse and order:
            distances[np.asarray(order, dtype=int)] = np.inf
        order.append(int(np.argmin(distances)))
    return order


def _kmeans(matrix: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    count = max(1, min(count, len(matrix)))
    centers = matrix[rng.choice(len(matrix), size=count, replace=False)].copy()
    labels = np.full(len(matrix), -1, dtype=int)
    for _ in range(50):
        distances = np.linalg.norm(matrix[:, None, :] - centers[None, :, :], axis=2)
        next_labels = np.argmin(distances, axis=1)
        if np.array_equal(next_labels, labels):
            break
        labels = next_labels
        for cluster in range(count):
            members = matrix[labels == cluster]
            if len(members):
                centers[cluster] = np.mean(members, axis=0)
    return labels


def _cluster_shuffle_order(matrix: np.ndarray, clusters: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    labels = _kmeans(matrix, clusters, rng)
    buckets: list[list[int]] = []
    for label in sorted(set(labels.tolist())):
        bucket = np.flatnonzero(labels == label).tolist()
        rng.shuffle(bucket)
        buckets.append(bucket)
    rng.shuffle(buckets)
    return [item for bucket in buckets for item in bucket]


def _markov_order(matrix: np.ndarray, clusters: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    labels = _kmeans(matrix, clusters, rng)
    transitions: dict[int, Counter[int]] = defaultdict(Counter)
    members: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        members[int(label)].append(index)
        if index + 1 < len(labels):
            transitions[int(label)][int(labels[index + 1])] += 1

    remaining = set(range(len(matrix)))
    state = int(rng.choice(list(members)))
    order: list[int] = []
    while remaining:
        choices = [index for index in members[state] if index in remaining]
        if not choices:
            choices = list(sorted(remaining))
        index = int(rng.choice(choices))
        order.append(index)
        remaining.remove(index)
        next_states = transitions.get(state)
        if next_states:
            states = np.asarray(list(next_states))
            weights = np.asarray(list(next_states.values()), dtype=float)
            state = int(rng.choice(states, p=weights / weights.sum()))
        else:
            state = int(rng.choice(list(members)))
    return order


def _constrained_random_order(segments: list[Segment], seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    result: list[int] = []
    remaining = list(range(len(segments)))
    while remaining:
        preferred = [
            index
            for index in remaining
            if not result
            or (
                segments[index].source != segments[result[-1]].source
                or abs(segments[index].index - segments[result[-1]].index) > 1
            )
        ]
        choices = preferred or remaining
        selected = int(rng.choice(choices))
        result.append(selected)
        remaining.remove(selected)
    return result
