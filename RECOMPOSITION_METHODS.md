# AudioMosaic Recomposition Methods

All methods operate on the source segments and acoustic features selected in the
Recomposition panel. If a target length is supplied, AudioMosaic trims or cycles the
resulting order to approximate that duration using whole segments.

## Feature sort

Sorts every source segment by one selected feature, from low to high. **Reverse sort
direction** changes the order from high to low.

Use this method for a gradual transformation, such as arranging speech from quiet to
loud or from dark to bright. Because the output follows a single ordered feature, it
is generally the clearest and most predictable method.

## Nearest-neighbor walk

Chooses a random starting segment and repeatedly moves to the closest unused segment
in the selected feature space.

Use this method when smooth timbral transitions are desired. Each transition resembles
the previous segment, but the complete path can still explore substantially different
material. The seed controls the starting point.

## Markov transition

Groups segments into feature clusters, learns the observed cluster-to-cluster
transitions in the original file, and generates a new sequence from that transition
pattern. The seed controls random choices within and between clusters.

Use this method to preserve a recognizable transition style from the source while
changing the exact order. The **Clusters** setting controls how coarsely the source
material is grouped.

## Similarity mashup

Uses only the source audio. It walks through every source segment in its original order
and follows each one with the nearest different segment in the selected feature space.
The matching segments may be reused.

Use this method to create echo-like or doubled phrases in which each original fragment
is immediately answered by related material. It does not use a target audio file.

## Cluster then shuffle

Groups similar source segments using the selected features, randomizes the order inside
each cluster, and then randomizes the cluster order.

Use this method to alternate between distinct regions of the source's timbre, harmony,
or energy. The **Clusters** setting determines the number of groups, while the seed
controls both types of shuffling.

## Random with constraints

Creates a seeded random order while preferentially avoiding immediate adjacency of
neighboring segments from the same source file.

Use this method for energetic fragmentation that remains less linear than the original
recording. A fixed seed reproduces the same result.

## Target-audio concatenative resynthesis

Analyzes a second audio file and treats its segments as a feature contour. For each
target segment, AudioMosaic selects the most similar source segment. Source segments
may be reused.

Use this method to approximate the timing, energy, timbre, or harmonic contour of a
target recording with the sonic material from another source. The selected features
determine what “similar” means, so choosing RMS energy emphasizes loudness, Chroma
emphasizes pitch-class content, and MFCC emphasizes timbre.

This method requires both source and target audio. Analyze the source first, select
and analyze the target in the Recomposition area, then render.

## Target Length

A value such as `2:30` asks the selected algorithm to produce approximately two minutes
and thirty seconds of audio. AudioMosaic preserves whole segments and cycles the
generated order when more material is needed. It stops at the whole-segment boundary
nearest the requested duration, so the final file may be slightly shorter or longer.
Crossfade overlap is included in the duration estimate.
