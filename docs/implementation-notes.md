# Implementation Notes

## 2026-07-25 — Post-artifact model-release exception

The initial 0.5B validation extraction wrote and hash-manifested the complete
activation artifact, then raised `FrozenInstanceError` while attempting to
delete the model reference during cleanup. The model-holder dataclass was made
mutable and cleanup now clears its references. The exception occurred after
artifact finalization and did not alter the activations.

## 2026-07-25 — Probe numeric precision and output directory

The initial layer-probe command emitted floating-point overflow warnings during
scikit-learn optimization and then failed when its result directory did not
exist. No result file or statistic was written or inspected.

Inspection of the pipeline identified float32 standardization as the numeric
risk: residual dimensions can have large offsets but tiny across-example
variance, allowing roundoff to be magnified. Probe inputs are now cast to
float64 before training and evaluation, with explicit finite-value assertions.
The result writer now creates its model directory. This is an implementation
correction and does not change the preregistered classifier, features, split,
selection rule, or metric.

## 2026-07-25 — Float16 inference invalidation

The first 1.5B integrity check found that every post-embedding activation was
non-finite under float16 MPS inference. Because the serializer also stored the
0.5B activations as float16, the earlier 0.5B probe was marked preliminary and
invalidated before the scale comparison. No 1.5B probe result was produced.

All primary model inference and activation storage now use float32. Extraction
checks every batch for finite values, and serialization refuses non-finite
arrays. The original float16 artifacts and preliminary 0.5B result are retained
under explicit `invalidated/float16/` directories and are excluded from all
confirmatory analysis.
