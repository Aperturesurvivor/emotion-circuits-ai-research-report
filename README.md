# Emotion Circuits Across Model Scale

> **AI-generated experimental research report — not peer reviewed.**
> OpenAI GPT-5.6 Sol, running in a high-reasoning configuration through Codex,
> designed, implemented, executed, analyzed, and drafted this study. Josiah
> Wilson initiated the question, provided the computing environment, observed
> the workflow, and authorized public release. He does not claim technical
> authorship or independent verification of the mathematical and statistical
> content.

This repository studies when emotion-related information in small language
models transitions from being merely decodable to being causally involved in
generation.

The project is organized as a staged study:

1. reproduce emotion-localization methods on an ungated small model;
2. extract context-controlled emotion directions;
3. test causal sufficiency and necessity using steering and ablation;
4. proceed to component localization only if the global causal mechanism
   passes its prespecified prerequisites;
5. repeat across model scale and report the result, including a negative
   causal result.

## Scientific status

Complete AI-generated experimental study; not externally peer reviewed or
independently validated by a domain expert. The analysis criteria were frozen
prospectively in
[`docs/preregistration.md`](docs/preregistration.md), with deviations recorded
in [`docs/preregistration-amendments.md`](docs/preregistration-amendments.md).

The central result is a dissociation. Held-out six-way balanced accuracy rose
from 0.601 in Qwen2.5-0.5B-Instruct to 0.701 in
Qwen2.5-1.5B-Instruct, but mean target-emotion steering effects fell from
0.0133 to 0.0015. Neither model passed the causal sufficiency, necessity, or
utility criteria, so the study finds decodable emotion-related information
but no candidate emotion circuit under the tested intervention.

The release and accountability boundary is documented in
[`AI_PROVENANCE.md`](AI_PROVENANCE.md). The publication-style manuscript is in
[`paper/main.tex`](paper/main.tex).
Its figures are in [`figures/`](figures/), and the public aggregate result
summary is retained in [`results/`](results/). Raw scored-generation tables,
prepared narratives, model weights, and activation tensors are intentionally
excluded from this public release.

## Upstream references

The local `external/` directory contains shallow, ignored clones of:

- Tak et al., *Mechanistic Interpretability of Emotion Inference in Large
  Language Models*, commit `efb4c842adbd171115dbb9a9f421646c89eb49c2`.
- Wang et al., *Do LLMs “Feel”? Emotion Circuits Discovery and Control*,
  commit `0757c8d53411d8bb5e0870d6f8d3d0ac7347668f`.

Their code and data retain their original licenses. This repository does not
redistribute participant metadata from the enVENT dataset; loaders select only
the narrative and emotion label columns.

## Local setup

```bash
uv venv --python 3.12
uv sync --locked --extra dev
source .venv/bin/activate
```

Run the deterministic unit tests:

```bash
pytest
```

Prepare privacy-minimized train and validation manifests from the upstream
enVENT narrative file:

```bash
emotion-scale prepare-envent \
  --source-csv external/emo-llm/data/enVent_gen_Data.csv
```

Run activation extraction and probing:

```bash
emotion-scale extract \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --split train \
  --max-per-emotion 120

emotion-scale extract \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --split validation

emotion-scale probe \
  --model Qwen/Qwen2.5-0.5B-Instruct
```

Large downloaded weights, prepared narratives, activation tensors, and raw
scored-generation tables are intentionally excluded from the public
repository. The complete local audit archive retains run manifests containing
model revisions, environment, seed, command arguments, input hashes, and
output hashes.

## Validation

```bash
uv run --extra dev ruff check .
uv run --extra dev pytest -q
```

See [`docs/reproducibility.md`](docs/reproducibility.md) for the full execution
sequence and [`docs/implementation-notes.md`](docs/implementation-notes.md)
for invalidated-run and numerical-stability records.
