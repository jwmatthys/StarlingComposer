# Starling Composer

Starling Composer is a local-first desktop tool for feature-driven audio recomposition. It loads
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
6. Play the preview directly in Starling Composer or download it as a WAV file.

Minimum, maximum, and fixed segment lengths are entered in milliseconds. Maximum length
defaults to 1000 ms and applies to every segmentation mode. Optionally, set a target
composition length such as `2:30`; most methods repeat or trim their segment order to
approximate that rendered duration. Target Audio Imitation follows or cycles the target
timeline using whole source segments, and uses the target file's full length when no
length is specified; the last segment may extend beyond it.
Select **Limit loudness jumps** to keep consecutive segments within 6 dB of RMS energy.
This requires RMS energy to be analyzed from the source, but it does not need to be selected
as a recomposition feature. The algorithm chooses a compatible alternative when necessary,
or repeats the current segment if no different segment is compatible. RMS is an approximation
of loudness, not a perceptual loudness measurement.
For cluster-based recomposition, set an inclusive minimum and maximum cluster count;
the seed chooses a count in that range for each render. The defaults are 6 and 10.

**Adaptive beats** tracks changing beat duration across the file and places boundaries using
power-of-two spans: quarter-beat, half-beat, one beat, two beats, and four beats. Stronger
onset activity and higher sensitivity favor shorter beat divisions; quieter regions favor
longer combinations.

Target Audio Imitation exposes target-audio selection inside the Recomposition area. Choose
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

## Recomposition methods

- Feature Gradient
- Random Walk
- Motif Wander
- Lévy Flight
- Style Imitation
- Self-Imitation: follows the source's sequence using similar alternate segments.
- Section Shuffle
- Fragmentation
- Target Audio Imitation

See [Recomposition Methods](RECOMPOSITION_METHODS.md) for detailed descriptions and
suggested uses.

## Standalone packages

The **Build standalone packages** GitHub Actions workflow builds Linux x86-64
AppImage and Debian packages, a Windows x64 installer, and an Apple Silicon macOS
disk image. After pushing these changes, open the repository's **Actions** tab,
select the workflow and a completed run, and download the desired artifact. You can
also start a build using **Run workflow**. The matching source archive is a separate
artifact. Pushing a git tag creates a GitHub release containing all four packages
and the matching source archive after the builds succeed.

- Linux: make the AppImage executable and run it, or install the `.deb` with
  `sudo apt install ./starlingcomposer_*.deb`. AppImages normally require FUSE; use
  `--appimage-extract-and-run` if FUSE is unavailable. The workflow builds on
  Ubuntu 22.04; other Linux systems still need their usual desktop libraries.
- Windows: run the setup executable.
- macOS: open the disk image and drag Starling Composer into Applications.

The Windows and macOS packages are unsigned, and the macOS app is not notarized.
Operating systems may warn or block them until the user explicitly approves them.
Signing and notarization require the corresponding developer credentials.

### Building locally

Build on the target operating system with Python 3.11 and the platform's packaging
tools. macOS builds require `strip` to reduce bundled binary sizes. Linux builds do
not strip bundled binaries because this can corrupt some shared libraries. macOS builds
also use `iconutil` to convert the shared Linux SVG icon into an app icon. On Linux,
install `dpkg-deb` and `appimagetool`, then:

```bash
python -m pip install ".[packaging]"
python packaging/freeze.py
python packaging/build_linux.py --appimagetool /path/to/appimagetool
```

Packages are written to `build/packages/`. Linux packages require at least the glibc
version of the machine that built them; use an older supported build host for wider
compatibility. The workflow contains the native Windows and macOS packaging steps.

## Run from source

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
starlingcomposer
```

Starling Composer processes audio locally. No audio or analysis data is uploaded.
