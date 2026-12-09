# Starling Composer Recomposition Methods

All methods operate on the source segments and acoustic features selected in the
Recomposition panel. A supplied target length asks for approximately that duration
using whole source segments.

## Feature Gradient

Arranges segments along a progression of one selected feature, from low to high.
**Reverse sort direction** changes the order from high to low.

Use this method for a gradual transformation, such as arranging speech from quiet to
loud or from dark to bright. Because the output follows a single ordered feature, it
is generally the clearest and most predictable method.

## Random Walk

Starts from a random segment and repeatedly chooses the most acoustically similar
unused segment, creating an organically evolving sequence.

Use this method when smooth timbral transitions are desired. Each transition resembles
the previous segment, but the complete path can still explore substantially different
material. The seed controls the starting point.

## Motif Wander

Repeats and revisits related material before wandering to another region, creating
motivic development and recurrence. It builds a path of nearest neighbors using the
selected features, starting with the first source segment, then samples groups of
nearby positions along that path. Segments may be repeated or omitted, and the seed
controls the sampling.

Use this method for repeating, varied fragments that move between acoustically related
regions. By default, the result contains as many segments as the source, though its
duration can differ; Target Length can trim or cycle the result.

## Lévy Flight

Starts at a random source segment and moves through related material, using
each source segment once. At each step, unused segments are ranked by distance from
the current segment. A power-law distribution favors nearby candidates while
occasionally selecting more distant ones. The seed controls the walk.

Use this method for mostly smooth acoustic transitions interrupted by occasional
timbral, harmonic, or energetic jumps. The selected features determine similarity;
as unused segments run out, even the nearest remaining choice may be distant.

## Style Imitation

Preserves characteristic transitions from the source while generating a new ordering.
It groups segments by acoustic similarity and learns the observed transitions between
groups using a Markov model. The seed controls random choices within and between groups.

Use this method to preserve a recognizable transition style from the source while
changing the exact order. The **Clusters** setting controls how coarsely the source
material is grouped.
For each render, the seed chooses a cluster count from the inclusive **Clusters**
range. The count is capped at the number of source segments.

## Self-Imitation

Recreates the shape and evolution of the source using alternate material from the same
recording. It follows every source segment in its original order and replaces it with the
most similar different segment according to the selected features.
The matching segments may be reused. If there is only one source segment, it is used.

Use this method to recreate the source's sequence of acoustic features using similar
material from the same file. It does not use a target audio file. Because matching
segments can have different lengths, the output duration can differ from the source.

## Section Shuffle

Groups related material into sections and rearranges those sections into a new form.
It clusters similar source segments using the selected features, randomizes the order
inside each cluster, and then randomizes the cluster order.

Use this method to alternate between distinct regions of the source's timbre, harmony,
or energy. For each render, the seed chooses a count from the inclusive **Clusters**
range and controls both types of shuffling. The count is capped at the number of source
segments.

## Fragmentation

Breaks the source into a less predictable order while avoiding overly linear playback.
It creates a seeded random order while preferentially avoiding immediate adjacency of
neighboring segments from the same source file when alternatives are available.

Use this method for energetic fragmentation that remains less linear than the original
recording. A fixed seed reproduces the same result.

## Target Audio Imitation

Follows the contour of another recording, selecting source segments that imitate its
changing characteristics. It analyzes the target recording and treats its segments as
a feature contour. As the output plays, it selects the most similar source segment for
the target audio at each new segment's start time. Source segments play in full, with
the selected crossfade, and may be reused. Target events that fall within a source
segment do not interrupt it, so their timing is approximated.

Use this method to approximate the timing, energy, timbre, or harmonic contour of a
target recording with the sonic material from another source. The selected features
determine what “similar” means, so choosing RMS energy emphasizes loudness, Chroma
emphasizes pitch-class content, and MFCC emphasizes timbre.

This method requires both source and target audio. Analyze the source first, select
and analyze the target in the Recomposition area, then render.

## Target Length

A value such as `2:30` asks the selected algorithm to produce approximately two minutes
and thirty seconds of audio. Starling Composer preserves whole segments and cycles the
generated order when more material is needed. It stops at the whole-segment boundary
nearest the requested duration, so the final file may be slightly shorter or longer.
Crossfade overlap is included in the duration estimate. For Target Audio Imitation, a
blank length follows the full target file; an explicit length extends or shortens the
target timeline, cycling it as needed. The final source segment plays in full, so the
render may extend past the requested length. Each crossfade is limited to less than
the length of either adjoining segment so playback continues to advance.
