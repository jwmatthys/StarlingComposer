# AudioMosaic

AudioMosaic is a local-first desktop tool for feature-driven audio recomposition. It loads
audio, segments it by onsets, beats, or a fixed duration, extracts modern acoustic features,
then rearranges the segments with a selection of deterministic and randomized algorithms.

## Workflow

1. Choose a source audio file.
2. Select a segmentation method and the acoustic features to extract. Hover over a
   feature for an explanation.
3. Analyze the source.
4. Choose which extracted features drive sorting, clustering, or similarity.
5. Select a recomposition algorithm and render a temporary preview with an optional
   crossfade specified in milliseconds (40 ms by default).
6. Play the preview directly in AudioMosaic or download it as a WAV file.

Minimum, maximum, and fixed segment lengths are entered in milliseconds. Maximum length
defaults to 1000 ms and applies to every segmentation mode. Optionally, set a target
composition length such as `2:30`; the selected algorithm will repeat or trim its segment
order to approximate that rendered duration.

**Adaptive beats** tracks changing beat duration across the file and places boundaries using
power-of-two spans: quarter-beat, half-beat, one beat, two beats, and four beats. Stronger
onset activity and higher sensitivity favor shorter beat divisions; quieter regions favor
longer combinations.

Target-based algorithms expose target-audio selection inside the Recomposition area. Choose
and analyze the target after analyzing the source; its segmentation and features will
match the source analysis. The bottom progress indicator shows whether source analysis,
target analysis, or rendering is active.

For word- or syllable-scale speech recomposition, use **Speech subphrases**. It uses
short-window onset detection, a minimum event spacing, and a hard 0.95-second cap to create
variable units that remain under one second. Detection sensitivity controls how many
subphrase events are retained.

**Speech phrases** is better for sentence- or thought-scale segments because it groups
speech using pauses. Increase minimum segment length when a recomposition should use longer
complete utterances.

## Algorithms

- Feature sort
- Nearest-neighbor walk
- Markov transition
- Similarity mashup: walks through each source segment and follows it with the most
  similar different source segment. Segments may be reused.
- Cluster then shuffle
- Random with constraints
- Target-audio concatenative resynthesis

See [Recomposition Methods](RECOMPOSITION_METHODS.md) for detailed descriptions and
suggested uses.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
audiomosaic
```

AudioMosaic processes audio locally. No audio or analysis data is uploaded.
