from pathlib import Path

from .algorithms import compose
from .audio import load_audio
from .features import extract_features
from .models import AudioData, Composition, Segment
from .rendering import export_composition
from .segmentation import segment_audio


def analyze(
    path: str | Path,
    features: list[str],
    method: str,
    sensitivity: float,
    min_duration: float,
    fixed_duration: float,
    max_duration: float = 1.0,
) -> tuple[AudioData, list[Segment]]:
    audio = load_audio(path)
    segments = segment_audio(
        audio,
        method,
        sensitivity,
        min_duration,
        fixed_duration,
        max_duration,
    )
    return audio, extract_features(segments, features)


def build_and_export(
    segments: list[Segment],
    features: list[str],
    algorithm: str,
    output_path: str | Path,
    *,
    seed: int,
    reverse: bool,
    crossfade_ms: float,
    target_segments: list[Segment] | None = None,
    clusters: int | tuple[int, int] = 6,
    write_manifest: bool = True,
    target_duration: float | None = None,
    limit_rms_jumps: bool = False,
) -> tuple[Composition, Path]:
    composition = compose(
        segments,
        algorithm,
        features,
        seed=seed,
        reverse=reverse,
        target_segments=target_segments,
        clusters=clusters,
        target_duration=target_duration,
        crossfade_ms=crossfade_ms,
        limit_rms_jumps=limit_rms_jumps,
    )
    output = export_composition(
        composition, output_path, crossfade_ms, manifest=write_manifest
    )
    return composition, output
