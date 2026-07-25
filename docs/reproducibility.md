# Reproducibility Record

## Upstream code snapshots

| Project | Commit |
|---|---|
| `aminbana/emo-llm` | `efb4c842adbd171115dbb9a9f421646c89eb49c2` |
| `Aurora-cx/EmotionCircuits-LLM` | `0757c8d53411d8bb5e0870d6f8d3d0ac7347668f` |

The ignored shallow clones live under `external/`.

## Local execution environment

- Hardware: Apple M4, 10 CPU/GPU cores, 16 GB unified memory.
- Primary accelerator: PyTorch MPS where supported.
- Python: 3.12.
- Package lock: `uv.lock`.
- Global experimental seed: 20260725.

Every generated artifact directory in the complete local archive contains a
JSON run manifest. Raw activation tensors, prepared narratives, and scored
generations are not included in the public release because they are large or
derive from upstream datasets. Public aggregate statistics, figures, source
code, and the final manuscript are committed.

## Known reproduction boundary

The original Llama 3.2 1B and 3B weights are gated. No Hugging Face credential
was present at study initialization. Consequently, the study reproduces the
published data-processing and probing principles on ungated Qwen2.5 models.
This is a method reproduction, not an exact checkpoint reproduction.

## Executed study

The two confirmatory checkpoints were:

| Model | Selected block | Held-out balanced accuracy | Mean causal effect |
|---|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B-Instruct` | 17/24 | 0.601 | 0.0133 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 27/28 | 0.701 | 0.0015 |

The command-line stages are exposed by:

```bash
uv run emotion-scale --help
```

They run in this order:

```text
prepare-envent
extract
probe
robustness
directions
validate-evaluator
sufficiency
necessity
fluency
analyze
```

Exact arguments, model revisions, seeds, input hashes, and output hashes are
stored in the local archive's JSON manifests under `artifacts/`. The public
repository includes an aggregate summary under `results/`; full scored
generations remain in the local audit archive. The prospective plan and each
decision-changing amendment are in
`docs/preregistration.md` and `docs/preregistration-amendments.md`.

## Final verification

```bash
uv sync --locked --extra dev
uv run --extra dev ruff check .
uv run --extra dev pytest -q
```

The manuscript can be compiled with Tectonic from the repository root:

```bash
cd paper
tectonic -X compile --outdir build main.tex
```
