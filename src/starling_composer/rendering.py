import json
from pathlib import Path

import numpy as np

from .audio import render_audio
from .models import Composition


def synthesize(composition: Composition, crossfade_ms: float = 40.0) -> tuple[np.ndarray, int]:
    if not composition.segments:
        raise ValueError("Cannot render an empty composition")
    sample_rate = composition.segments[0].sample_rate
    overlap_samples = max(0, round(crossfade_ms * sample_rate / 1000))
    if composition.event_durations is not None:
        return _synthesize_timed(composition, sample_rate, overlap_samples), sample_rate
    output = np.empty(0, dtype=np.float32)
    for segment in composition.segments:
        if segment.sample_rate != sample_rate:
            raise ValueError("All segments must have the same sample rate")
        samples = np.asarray(segment.samples, dtype=np.float32)
        overlap = min(overlap_samples, len(output), len(samples))
        if overlap:
            fade_out = np.linspace(1.0, 0.0, overlap, endpoint=False, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, overlap, endpoint=False, dtype=np.float32)
            output[-overlap:] = output[-overlap:] * fade_out + samples[:overlap] * fade_in
            output = np.concatenate((output, samples[overlap:]))
        else:
            output = np.concatenate((output, samples))
    return output, sample_rate


def _synthesize_timed(
    composition: Composition, sample_rate: int, overlap_samples: int
) -> np.ndarray:
    durations = composition.event_durations
    assert durations is not None
    if len(durations) != len(composition.segments):
        raise ValueError("Each timed segment must have an event duration")
    output = []
    elapsed = 0.0
    previous_samples = None
    previous_length = 0
    previous_slot_length = 0
    for segment, duration in zip(composition.segments, durations, strict=True):
        if segment.sample_rate != sample_rate:
            raise ValueError("All segments must have the same sample rate")
        samples = np.asarray(segment.samples, dtype=np.float32)
        if not len(samples) or duration <= 0:
            raise ValueError("Timed segments and their durations must be nonempty")
        start = round(elapsed * sample_rate)
        elapsed += duration
        length = round(elapsed * sample_rate) - start
        slot = np.resize(samples, length)
        overlap = min(overlap_samples, previous_slot_length, length)
        if overlap and previous_samples is not None:
            continuation = previous_samples[
                (np.arange(overlap) + previous_length) % len(previous_samples)
            ]
            fade_in = np.linspace(0.0, 1.0, overlap, endpoint=False, dtype=np.float32)
            slot[:overlap] = continuation * (1.0 - fade_in) + slot[:overlap] * fade_in
        output.append(slot)
        previous_samples = samples
        previous_length = length
        previous_slot_length = length
    return np.concatenate(output)


def export_composition(
    composition: Composition,
    path: str | Path,
    crossfade_ms: float = 40.0,
    manifest: bool = True,
) -> Path:
    samples, sample_rate = synthesize(composition, crossfade_ms)
    output_path = render_audio(samples, sample_rate, path)
    if manifest:
        data = {
            "algorithm": composition.algorithm,
            "seed": composition.seed,
            "output": str(output_path),
            "segments": [
                {
                    "source": str(segment.source),
                    "index": segment.index,
                    "start_seconds": segment.start_time,
                    "duration_seconds": segment.duration,
                }
                for segment in composition.segments
            ],
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
    return output_path
