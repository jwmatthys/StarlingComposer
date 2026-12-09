import json
from pathlib import Path

import numpy as np

from .audio import render_audio
from .models import Composition, crossfade_length


def synthesize(composition: Composition, crossfade_ms: float = 40.0) -> tuple[np.ndarray, int]:
    if not composition.segments:
        raise ValueError("Cannot render an empty composition")
    sample_rate = composition.segments[0].sample_rate
    overlap_samples = max(0, round(crossfade_ms * sample_rate / 1000))
    output = np.empty(0, dtype=np.float32)
    previous_length = 0
    for segment in composition.segments:
        if segment.sample_rate != sample_rate:
            raise ValueError("All segments must have the same sample rate")
        samples = np.asarray(segment.samples, dtype=np.float32)
        overlap = (
            crossfade_length(previous_length, len(samples), overlap_samples)
            if composition.target_timed
            else min(overlap_samples, len(output), len(samples))
        )
        if overlap:
            fade_out = np.linspace(1.0, 0.0, overlap, endpoint=False, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, overlap, endpoint=False, dtype=np.float32)
            output[-overlap:] = output[-overlap:] * fade_out + samples[:overlap] * fade_in
            output = np.concatenate((output, samples[overlap:]))
        else:
            output = np.concatenate((output, samples))
        previous_length = len(samples)
    return output, sample_rate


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
