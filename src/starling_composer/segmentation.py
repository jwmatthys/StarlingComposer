import librosa
import numpy as np

from .models import AudioData, Segment

SEGMENTATION_METHODS = (
    "Onsets",
    "Speech subphrases",
    "Beats",
    "Adaptive beats",
    "Speech phrases",
    "Fixed duration",
)


def segment_audio(
    audio: AudioData,
    method: str = "Onsets",
    sensitivity: float = 0.5,
    min_duration: float = 0.08,
    fixed_duration: float = 0.5,
    max_duration: float = 1.0,
) -> list[Segment]:
    if method not in SEGMENTATION_METHODS:
        raise ValueError(f"Unknown segmentation method: {method}")
    if min_duration <= 0 or fixed_duration <= 0 or max_duration <= 0:
        raise ValueError("Segment durations must be positive")
    if max_duration < min_duration:
        raise ValueError("Maximum segment length must be at least the minimum length")

    boundaries = _boundaries(
        audio,
        method,
        sensitivity,
        min_duration,
        fixed_duration,
        max_duration,
    )
    segments: list[Segment] = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=False)):
        samples = audio.samples[start:end].copy()
        if samples.size:
            segments.append(
                Segment(
                    index=index,
                    start_sample=int(start),
                    end_sample=int(end),
                    samples=samples,
                    sample_rate=audio.sample_rate,
                    source=audio.path,
                )
            )
    if not segments:
        raise ValueError("Segmentation produced no segments")
    return segments


def _boundaries(
    audio: AudioData,
    method: str,
    sensitivity: float,
    min_duration: float,
    fixed_duration: float,
    max_duration: float,
) -> np.ndarray:
    sample_count = len(audio.samples)
    if method == "Fixed duration":
        raw = np.arange(0, sample_count, max(1, round(fixed_duration * audio.sample_rate)))
    elif method == "Speech subphrases":
        raw = _speech_subphrase_boundaries(audio, sensitivity)
    elif method == "Beats":
        _, frames = librosa.beat.beat_track(y=audio.samples, sr=audio.sample_rate, units="frames")
        raw = librosa.frames_to_samples(frames)
    elif method == "Adaptive beats":
        raw = _adaptive_beat_boundaries(audio, sensitivity)
    elif method == "Speech phrases":
        raw = _speech_phrase_boundaries(audio, sensitivity)
    else:
        hop_length = 512
        onset_env = librosa.onset.onset_strength(
            y=audio.samples, sr=audio.sample_rate, hop_length=hop_length
        )
        peak = float(np.max(np.abs(onset_env), initial=0.0))
        if peak == 0:
            return _merge_boundaries(
                np.asarray([], dtype=int),
                sample_count,
                audio.sample_rate,
                min_duration,
            )
        normalized_env = onset_env / peak
        level = float(np.clip(sensitivity, 0.0, 1.0))
        delta = 0.12 - 0.11 * level
        frames = librosa.onset.onset_detect(
            onset_envelope=normalized_env,
            sr=audio.sample_rate,
            hop_length=hop_length,
            normalize=False,
            backtrack=False,
            delta=max(delta, 0.01),
        )
        if frames.size:
            frames = librosa.onset.onset_backtrack(frames, normalized_env)
        raw = librosa.frames_to_samples(frames, hop_length=hop_length)

    boundaries = _merge_boundaries(raw, sample_count, audio.sample_rate, min_duration)
    boundaries = _cap_intervals(
        boundaries,
        sample_count,
        audio.sample_rate,
        minimum_duration=min_duration,
        maximum_duration=max_duration,
    )
    return boundaries


def _merge_boundaries(
    raw: np.ndarray, sample_count: int, sample_rate: int, min_duration: float
) -> np.ndarray:
    points = np.unique(np.concatenate(([0], np.asarray(raw, dtype=int), [sample_count])))
    points = points[(points >= 0) & (points <= sample_count)]
    minimum = max(1, round(min_duration * sample_rate))
    merged = [int(points[0])]
    for point in points[1:-1]:
        if int(point) - merged[-1] >= minimum:
            merged.append(int(point))
    if sample_count - merged[-1] < minimum and len(merged) > 1:
        merged[-1] = sample_count
    elif merged[-1] != sample_count:
        merged.append(sample_count)
    return np.asarray(merged, dtype=int)


def _speech_phrase_boundaries(audio: AudioData, sensitivity: float) -> np.ndarray:
    level = float(np.clip(sensitivity, 0.0, 1.0))
    intervals = librosa.effects.split(
        audio.samples,
        top_db=45.0 - 20.0 * level,
        frame_length=2048,
        hop_length=512,
    )
    if len(intervals) == 0:
        return np.asarray([], dtype=int)

    max_gap = round((0.8 - 0.4 * level) * audio.sample_rate)
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and int(start) - merged[-1][1] <= max_gap:
            merged[-1][1] = int(end)
        else:
            merged.append([int(start), int(end)])

    boundaries = [0]
    for previous, current in zip(merged[:-1], merged[1:], strict=False):
        boundaries.append((previous[1] + current[0]) // 2)
    boundaries.append(len(audio.samples))
    return np.asarray(boundaries, dtype=int)


def _speech_subphrase_boundaries(audio: AudioData, sensitivity: float) -> np.ndarray:
    hop_length = 256
    envelope = librosa.onset.onset_strength(
        y=audio.samples,
        sr=audio.sample_rate,
        hop_length=hop_length,
    )
    peak = float(np.max(np.abs(envelope), initial=0.0))
    if peak == 0:
        return np.asarray([], dtype=int)

    level = float(np.clip(sensitivity, 0.0, 1.0))
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope / peak,
        sr=audio.sample_rate,
        hop_length=hop_length,
        normalize=False,
        backtrack=False,
        wait=max(1, round(0.08 * audio.sample_rate / hop_length)),
        delta=0.08 - 0.055 * level,
        units="frames",
    )
    if frames.size:
        frames = librosa.onset.onset_backtrack(frames, envelope / peak)
    return librosa.frames_to_samples(frames, hop_length=hop_length)


def _adaptive_beat_boundaries(audio: AudioData, sensitivity: float) -> np.ndarray:
    hop_length = 512
    onset_envelope = librosa.onset.onset_strength(
        y=audio.samples,
        sr=audio.sample_rate,
        hop_length=hop_length,
    )
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_envelope,
        sr=audio.sample_rate,
        hop_length=hop_length,
        units="frames",
    )
    beat_samples = librosa.frames_to_samples(beat_frames, hop_length=hop_length)
    beat_samples = beat_samples[
        (beat_samples >= 0) & (beat_samples < len(audio.samples))
    ]
    if len(beat_samples) < 2:
        return np.asarray([], dtype=int)

    local_durations = np.diff(
        np.concatenate((beat_samples, [len(audio.samples)]))
    )
    beat_times = librosa.samples_to_frames(
        beat_samples, hop_length=hop_length
    )
    strengths = onset_envelope[
        np.clip(beat_times, 0, len(onset_envelope) - 1)
    ]
    if np.ptp(strengths) > 0:
        strengths = (strengths - np.min(strengths)) / np.ptp(strengths)
    else:
        strengths = np.full_like(strengths, 0.5)

    level = float(np.clip(sensitivity, 0.0, 1.0))
    boundaries = [0]
    beat_index = 0
    while beat_index < len(beat_samples):
        duration = max(1, int(local_durations[beat_index]))
        strength = float(strengths[beat_index])
        score = np.clip(strength * 0.7 + level * 0.3, 0.0, 1.0)
        multiplier = (4.0, 2.0, 1.0, 0.5, 0.25)[
            max(0, min(4, round(score * 4)))
        ]
        start = int(beat_samples[beat_index])
        end = min(len(audio.samples), start + round(multiplier * duration))
        if boundaries[-1] != start:
            boundaries.append(start)
        if multiplier < 1:
            division_count = round(1 / multiplier)
            for division in range(1, division_count):
                point = start + round(division * duration * multiplier)
                if point > boundaries[-1]:
                    boundaries.append(point)
        if end > boundaries[-1]:
            boundaries.append(end)
        beat_index = max(
            beat_index + 1,
            int(np.searchsorted(beat_samples, end, side="left")),
        )
    boundaries.append(len(audio.samples))
    return np.asarray(boundaries, dtype=int)


def _cap_intervals(
    raw: np.ndarray,
    sample_count: int,
    sample_rate: int,
    minimum_duration: float,
    maximum_duration: float,
) -> np.ndarray:
    points = np.unique(np.concatenate(([0], np.asarray(raw, dtype=int), [sample_count])))
    max_samples = max(1, round(maximum_duration * sample_rate))
    min_samples = max(1, round(minimum_duration * sample_rate))
    capped: list[int] = []
    for start, end in zip(points[:-1], points[1:], strict=False):
        capped.append(int(start))
        interval_length = int(end) - int(start)
        if interval_length > max_samples:
            division_count = int(np.ceil(interval_length / max_samples))
            for division in range(1, division_count):
                point = int(start) + round(division * interval_length / division_count)
                if point - capped[-1] >= min_samples:
                    capped.append(point)
    capped.append(sample_count)
    return np.asarray(capped, dtype=int)
