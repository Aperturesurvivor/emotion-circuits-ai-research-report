# Preregistration Amendments

## Amendment 1 — enVENT narrative split

Date: 2026-07-25
Timing: before any model weights were downloaded and before any activation,
probe, or intervention result was observed.

The initial preregistration incorrectly treated `enVent_val_Data.csv` as an
out-of-domain narrative validation file. Inspection showed that its
`annotator_emotion` column contains validation labels rather than event
narratives. The narrative-bearing `enVent_gen_Data.csv` includes survey-round
identifiers, so the fixed split is now:

- training: rounds 2, 3, 4, and 5;
- held-out validation: round 6;
- excluded: rounds 7–9, which lack several confirmatory emotion classes.

This correction was made entirely from source schema and class-count
inspection. No model outputs or probe results existed when it was made.

## Amendment 2 — bounded causal pilot implementation

Date: 2026-07-25
Timing: after the representation probes, before any steering, ablation, or
independent-evaluator result was observed.

The causal stage is fixed as a compute-bounded pilot:

- Direction-estimation set: 24 deterministically sampled SEV training
  skeletons, using the neutral event and all six emotion instructions.
- Strength-development set: 12 disjoint SEV training skeletons.
- Held-out sufficiency set: 36 deterministically sampled `test_set.jsonl`
  skeletons, using neutral events.
- Held-out necessity set: the first 18 of those 36 skeletons.
- Responses: greedy decoding, at most 32 new tokens.
- Directions: group-centered, cross-context centroid contrasts at every
  residual-stream block output, normalized to unit length.
- Injection window: the five block outputs centered on the best layer selected
  by training-only cross-validation. Hidden-state index `h` maps to transformer
  block `h-1`.
- Scaling: direction times the current token residual RMS and the prespecified
  alpha.
- Independent evaluator:
  `j-hartmann/emotion-english-distilroberta-base`, with `joy` mapped to
  `happiness`.
- Primary controls: five deterministic norm-matched Gaussian directions and
  five within-context label-shuffled direction estimates.
- Bootstrap unit: held-out scenario skeleton.

This amendment bounds runtime and makes the intervention site unambiguous.
The held-out SEV test file had not been used for model or evaluator inference
when these choices were recorded.

## Amendment 3 — non-positive development-gain edge case

Date: 2026-07-25
Timing: after observing that all 1.5B development gains were non-positive,
before generating any 1.5B held-out intervention output.

The phrase “smallest strength reaching 90% of the maximum gain” is undefined
when the maximum development gain is negative: multiplying it by 0.9 creates a
threshold larger than the observed maximum. The deterministic rule is now:

- if the maximum gain is positive, retain the original 90% rule;
- if all gains are non-positive, select the tested strength with the largest
  (least negative) gain, breaking ties toward the smaller strength.

The 0.5B selection was positive and is unchanged.
