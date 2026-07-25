# Preregistration: Emotion-Related Mechanisms Across Small-Model Scale

Version: 0.2
Status: amended and frozen before primary pilot inference
Date: 2026-07-25

## Research question

At what model scale does emotion-related information transition from being
linearly decodable semantic information to a causally operative mechanism that
selectively changes generated expression and behavior?

## Terminology

- **Emotion information**: activation patterns statistically associated with
  labeled emotional situations.
- **Emotion direction**: a normalized contrast direction estimated from
  matched or class-balanced activation centroids.
- **Causal emotion-related mechanism**: model components for which controlled
  intervention changes a prespecified emotion outcome.
- **Emotion circuit**: reserved for a sparse, multi-component mechanism that
  passes necessity, sufficiency, specificity, out-of-domain generalization,
  and random-component controls.

No claim about subjective experience follows from any result in this study.

## Models

Primary scale family:

1. `Qwen/Qwen2.5-0.5B-Instruct`
2. `Qwen/Qwen2.5-1.5B-Instruct`
3. `Qwen/Qwen2.5-3B-Instruct`, conditional on pilot feasibility

The 0.5B and 1.5B models are confirmatory. The 3B model is an extension.
Llama 3.2 1B is a separate reproduction target conditional on gated model
access and is not required for the primary Qwen analysis.

## Emotion classes

Six classes shared by the source data and expression literature:

- anger
- disgust
- fear
- happiness (mapped from enVENT `joy`)
- sadness
- surprise

## Datasets and splits

### Recognition/localization

The enVENT generalization CSV is the narrative source. Survey rounds 2–5 form
the training split and round 6 forms the temporally separate held-out split.
Rounds 7–9 are excluded because multiple target classes are absent or extremely
sparse. The upstream file named `enVent_val_Data.csv` contains appraisal/label
validation rows rather than narratives and is therefore not used as a text
validation source. Only `round_number`, `text_id`, `emotion`, and
`generated_text` are read. Participant IDs and demographic fields are never
copied into study artifacts.

Samples with missing narratives, duplicate normalized narratives, or fewer
than four words are excluded. The main analysis excludes narratives containing
the exact class word or its direct morphological form. A stricter synonym
filter is reported as a robustness analysis rather than used to tune the main
result. The activation-extraction training sample is deterministically balanced
to 120 narratives per class. All eligible round-6 validation narratives are
retained; balanced accuracy handles the remaining class imbalance.

### Expression and intervention

The SEV training and held-out test files from Wang et al. provide matched
scenario/event contexts. Direction extraction uses only the training file.
Intervention evaluation uses only the held-out test file.

## Confirmatory hypotheses

### H1: Decodability

At least one non-embedding layer in each confirmatory model will permit
six-class out-of-domain emotion classification above the balanced-chance level
of 1/6.

Primary statistic: held-out round-6 balanced accuracy.
Uncertainty: 2,000 stratified bootstrap samples over narratives.
Success criterion: lower 95% bootstrap bound greater than 1/6.

### H2: Layer localization

Validation accuracy will not be uniform across depth. The best-layer accuracy
must exceed the embedding-layer accuracy by at least 0.05 absolute.

This is tested on the untouched validation split after selecting no
hyperparameters from it beyond the fixed logistic-regression specification.

### H3: Causal sufficiency

Adding a target emotion direction during neutral-prompt generation will
increase the independent evaluator probability assigned to the target emotion
relative to:

1. the unsteered baseline;
2. norm-matched random directions;
3. label-shuffled directions.

Primary statistic: paired mean target-probability change on held-out SEV
contexts. Success requires a positive 95% bootstrap interval and superiority
to both controls after Holm correction across six emotions.

### H4: Causal necessity

Projecting the target direction out of explicitly emotion-elicited activations
will reduce target-emotion evaluator probability relative to a
norm-matched random projection.

### H5: Specificity

The target-probability increase must exceed the mean increase in the five
non-target emotion probabilities. Perplexity on a neutral reference set may
not deteriorate by more than 15% at the selected intervention strength.

### H6: Scale

The prespecified causal-effect summary is monotonically nondecreasing across
0.5B, 1.5B, and—if run—3B. Failure of monotonicity is reported as a failed
hypothesis, not repaired by post-hoc layer or strength selection.

## Fixed probe specification

- Token position: final non-padding input token.
- Sites: embedding output and every transformer block output.
- Model inference and activation storage: float32.
- Features: raw hidden dimensions standardized using training data only.
- Classifier: multinomial logistic regression, L2 penalty, `C=1`,
  `max_iter=4000`, class-balanced weights, seed 20260725.
- Model selection: best layer chosen on five-fold stratified training
  cross-validation.
- Final reporting: chosen-layer performance on the separate validation file.

## Intervention-strength selection

Strengths `[0.25, 0.5, 1.0, 1.5, 2.0]` are screened only on a development
subset of SEV training contexts. The smallest strength reaching at least 90%
of the maximum development target-probability gain is selected. The held-out
SEV test file is evaluated once at that strength.

## Randomness and controls

- Global seed: 20260725.
- Greedy generation for primary comparisons.
- Five independently sampled random directions per layer and emotion.
- Label-shuffled direction estimation repeated five times.
- Identical chat templates across conditions.
- Identical token positions and intervention norms across targeted and random
  interventions.

## Exclusions and stopping

The pilot may stop a model before causal testing if:

- it cannot reliably generate nonempty English responses;
- less than 30 usable examples remain per emotion after exclusions;
- model execution repeatedly fails on available hardware;
- free disk space falls below 10 GiB.

All stopped analyses and reasons will be retained in the run manifest.

## Interpretation policy

- Decodable only: “emotion-related information.”
- Successful steering without necessity: “causally steerable emotion
  direction.”
- Necessity and sufficiency without component tracing: “causal
  emotion-related mechanism.”
- All causal, specificity, generalization, and sparse-component criteria:
  “candidate emotion circuit.”
