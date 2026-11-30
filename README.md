# VSRAQ experimental reproduction

This repository implements **Value-and-Structure Routing Alignment for
Quantization (VSRAQ)** from [arXiv:2606.05688](https://arxiv.org/abs/2606.05688).
It is an independent reproduction, not official author code.

No public implementation was available when this repository was created. The
search covered the arXiv abstract and TeX source, GitHub repository/code/commit
search, public author and Nota repositories, and the AutoRound tracker. The only
implementation-related result was [AutoRound issue #2008](https://github.com/intel/auto-round/issues/2008),
an open request to add VSRAQ.

## What is implemented

- The exact value objective: top-k logit MSE plus sensitivity-weighted sigmoid
  score MSE.
- The exact structure objective: adjacent top-k softplus rank loss plus cutoff
  boundary-margin reconstruction.
- A model-neutral router discovery/capture layer, padding-aware losses, streaming
  top-k Jaccard metrics, and JSON/CSV routing reports.
- An external AutoRound algorithm plugin with baseline, TopK-MSE, and VSRAQ modes.
- Deterministic NVIDIA reasoning calibration-mixture construction, paper-scale
  model configs, lm-evaluation-harness wrappers, and CPU tests.

## Installation

Python 3.10 or 3.11 is recommended for paper-scale experiments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[all]'
pytest
```

AutoRound is intentionally a dependency rather than vendored code. The plugin
supports its 0.15–0.17 algorithm API. Large experiments require model/dataset
access, substantial checkpoint storage, and GPUs appropriate to 30B–102B MoE
models. Unit and synthetic integration tests run on CPU.

## Paper objective

For full-precision router logits `z_fp`, quantized logits `z_q`, and rankings
defined by `z_fp`, the implementation minimizes:

```text
L = L_recon + lambda_router * (L_value + L_structure)
L_value = (1-alpha) * L_topk + alpha * L_sigmoid
L_structure = beta_rank * L_rank + beta_margin * L_margin
```

Defaults exactly follow the paper: `b=1`, `alpha=0.3`, `gamma=1`,
`epsilon_weight=1e-3`, `rank_margin=0`, `beta_rank=0.01`, and
`beta_margin=0.05`. The model-specific coefficient is 0.01 for Solar and 0.1
for Nemotron.

## Quick validation

```bash
pip install -e '.[dev]'
pytest -q
```

The tests cover every equation, masks, edge cases, gradients, hook cleanup,
Jaccard aggregation, and a synthetic MoE-style optimization in which routing
agreement must improve.

### Pretrained fake-quantization pilot

The text-only Qwen3.6 pilot uses the local checkpoint in
`configs/qwen36_fake_quant_pilot.yaml`. It compares BF16, RTN, reconstruction-only
AutoRound, TopK-MSE, and VSRAQ using **actual groupwise quantize/dequantize
weights**, not noise injection or unrestricted floating-point weight training.
Optional integration tests exercise all three optimized objectives through the
installed AutoRound implementation and check that router losses receive gradients.
The plugin runners use AutoRound's algorithm entry point directly: the local
development release's public compatibility wrapper drops `dataset` and
`batch_size` when `alg_configs` is supplied. The pilot explicitly checks that
its calibration loader and batch size survive initialization rather than
silently accepting upstream defaults.

```bash
# Choose a currently idle, healthy physical GPU; never use GPU 7.
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for method in fp rtn baseline topk vsraq; do
  python -m vsraq.fake_quant_validation configs/qwen36_fake_quant_pilot.yaml \
    --method "$method" || exit $?
done
```

The runner resolves GPU indices/UUIDs with `nvidia-smi`, rejects physical GPU 7
and busy GPUs before loading, and only exposes one card. This is a best-effort
idle check, not a reservation against other users starting jobs later.
Change the local checkpoint/data paths and output directory in the YAML for
another machine. A new output directory is required when changing the recipe;
completed method results are never overwritten.

The bounded default quantizes decoder blocks **0, 19, and 39 out of 40** with
symmetric W4A16, group size 128, 20 optimization iterations, and seed 42.
Routers, other blocks, embeddings, and the output head retain BF16.
Calibration uses eight disjoint 128-token WikiText-2 **train** windows;
evaluation uses eight independently sampled **test** windows (1,016 next-token
predictions). References use the same AutoRound MoE layout as the students.
Each method starts from the original checkpoint, with identical samples and
quantization coverage. Quantized-input propagation is disabled for this
controlled block-local pilot. The Qwen router uses softmax; applying the paper's
sigmoid-sensitive auxiliary objective here is an extrapolation, not a replication
of its Solar/Nemotron settings. `lambda_router=0.1` is a pilot setting, not tuned
on the held-out split.

Results under `outputs/qwen36-w4a16-pilot/` include:

- `summary.json` / `summary.csv`: perplexity, NLL, selected-block and all-layer
  top-8 Jaccard. Per-layer scores and valid-token counts are in each method's
  `metrics.json`; all-layer averages also include unquantized layers.
- Per-method manifests: resolved recipe, checkpoint index/config hashes and
  shard sizes/mtimes, dataset/token hashes, environment and quantized layer list.
- Exact calibration/evaluation token windows and BF16 router references.
- By default, CPU state dictionaries of the three dequantized blocks for every
  quantized method. These use AutoRound's unfused module names; restore them
  with `load_state_dict` into the same materialized AutoRound model layout, not
  directly into fused Transformers experts. These are **partial block artifacts**,
  not standalone Hugging Face checkpoints or packed INT4 kernels.

Every quantized linear layer is audited on up to four evenly spaced weight rows:
values must be finite, changed from BF16, and contain at most 16 distinct values
per quantization group. This is a sampled weight-grid check, not a full tensor
proof. The experiment reports measured outcomes without asserting that VSRAQ
must beat the controls. Eight short evaluation windows and three quantized blocks
are sufficient for a wiring pilot, **not** for paper-scale accuracy claims or
statistical significance.

#### Local W4A16 INT4 pilot result (2026-11-24)

Completed on physical GPU 0 (A100-SXM4-80GB), with GPU 7 excluded.
All four quantized methods passed the sampled grid/change audit for all **2,326**
target linear layers, and their saved block state dictionaries were checked.
The environment was PyTorch 2.7.0+cu126, Transformers 5.12.0, and the locally
installed AutoRound development build `0.13.0.dev823+gdae72212`, rather than a
tagged release in the installation range above.

See the [complete INT4 results and paper comparison](docs/PAPER_NOTES.md#local-results-qwen36-w4a16-int4).
VSRAQ slightly reduced perplexity relative to reconstruction-only AutoRound
(13.37965 to 13.34501), but selected-block routing agreement declined (0.87288
to 0.86402). TopK-MSE had the lowest quantized perplexity. This three-block,
single-seed run validates the fake-quantization path, not a consistent quality
advantage. The expanded and full-model INT4 stages did not run.
Sampling is seeded, but the installed CUDA attention backward kernel warns of
non-determinism; these results are not claimed to be bitwise reproducible.

### Larger INT4 and W4A4 MXFP4 campaign

`configs/qwen36_fake_quant_campaign.yaml` defines the expanded experiment:

| Setting | Value |
|---|---|
| Calibration seeds | 42, 43, 44 |
| Calibration per seed | 128 disjoint train windows, 2,048 tokens each |
| Optimization | 1,000 iterations per selected block; batch size 1 |
| Held-out evaluation | The same 64 test windows of 1,024 tokens for every seed/method |
| Predictions per evaluation | 65,472, excluding each window's first token |
| Controls | BF16, RTN, reconstruction-only, TopK-MSE, VSRAQ |
| Router coefficient | 0.1, fixed in advance for both formats |
| Weight checkpoint retention | Disabled; keep metrics, manifests, token windows and FP routing references |

Two formats are compared:

- **W4A16 INT4:** symmetric integer weights, group size 128; BF16 activations.
- **W4A4 MXFP4:** E2M1 weights and activations with group-32 E8M0 shared
  exponents; dynamic activation quantization. Floating-point accumulation and
  quantize/dequantize simulation are used on the A100, not packed FP4 kernels.

The runner verifies MXFP4 weight samples against the E2M1 codebook and
power-of-two shared exponents. During held-out evaluation it intercepts real
activation quantizer calls once per invoked target layer, checks their output
values/scales, and verifies that inputs actually change. Layers whose experts
are not visited are counted as unobserved, not silently reported as tested.
Activation wrappers remain enabled throughout evaluation; this is not a
weight-only MXFP4 experiment. INT4 versus MXFP4 changes both the weight format
and activation precision, so it is not a pure activation-only ablation.

The stage order is **expanded MXFP4 → expanded INT4 → full MXFP4 → full INT4**.
Expanded stages use blocks 0, 19, 39; full stages quantize eligible projections
in **all 40 text decoder blocks**, leaving routing modules, embeddings, output
head, vision, and unsupported modules at their original precision. Each stage
must finish all methods and seeds before the next starts. Both formats retain
the pilot's block-local FP calibration inputs, rather than enabling quantized
input propagation. This is a larger independent validation, not an exact
Solar/Nemotron paper reproduction.

```bash
# One healthy idle GPU per seed. Never include physical GPU 7.
python -m vsraq.campaign configs/qwen36_fake_quant_campaign.yaml --gpus 0 2 3
```

Use a persistent job runner for this multi-hour/multi-day campaign. GPU UUIDs
are resolved before launch and locked against other instances of this runner;
the idle checks cannot reserve cards against unrelated software. A job that
finds another user occupying its GPU fails instead of sharing that card.
The controller skips validated, completed methods on restart, but does not
resume halfway through quantizing a model because weight checkpoints are
disabled. A failed stage blocks later stages; other workers already processing
that stage may finish their work.

Monitor `outputs/qwen36-fake-quant-campaign/status.json`, per-method
`progress.json` (block/iteration or evaluated samples), and each seed's method
logs. JSON updates are atomic. Stage-level `aggregate.json` reports every
seed, mean/sample standard deviation, and paired deltas versus the same-seed
reconstruction baseline; incomplete results are explicitly marked incomplete.
Three seeds alone do not establish statistical significance. Evaluation NLL
is computed in token chunks to avoid a large FP32 logits allocation.

### Reasoning-data MoE objective ablation

The [MoE ablation recipe](configs/qwen36_moe_ablation.yaml) is separate from the
WikiText campaign. It keeps W4A4 MXFP4 fixed and adds value-only and
structure-only objectives, with the original component coefficients unchanged.
It compares seven methods on blocks 0, 19, and 39; all three seeds must complete
before the 40-text-block comparison (BF16 reference, reconstruction-only,
TopK-MSE, and VSRAQ). The controller uses physical GPUs 1, 2, 5, and 6.
GPU 7 is excluded. No weight
checkpoints are saved.

Prepare the calibration data before allocating GPUs. Provide a YAML with a
`sources` list in this order: `nvidia/OpenCodeReasoning`,
`nvidia/OpenScienceReasoning-2`, `nvidia/OpenMathReasoning`. Each entry requires
`name`, a 40-character Hub commit `revision`, `config` (or `null` for the
default), `split`, `prompt_field`, and `answer_field` matching that revision's
schema. Preparation records per-source quotas and shuffled stream positions
and checks exact normalized prompt overlap with GSM8K. That check does not
detect paraphrases or guarantee absence of contamination.

```bash
python -m vsraq.reasoning_data configs/qwen36_moe_ablation.yaml configs/qwen36_reasoning_sources.yaml
python -m vsraq.campaign configs/qwen36_moe_ablation.yaml --gpus 1 2 5 6
```

The campaign refuses to launch without provenance-checked calibration windows.
The evaluation uses fixed GSM8K test windows for top-8 routing agreement,
zero-shot ARC-Challenge normalized accuracy and MMLU accuracy via lm-eval, and
WikiText test perplexity as a secondary metric. Upstream lm-eval loads the
original BF16 checkpoint once for both stages; quantized scoring uses the
in-memory fake-quantized model. The shared BF16 score is not an independent
measurement per seed. The other GPUs prepare routing references and run
quantized jobs without waiting for BF16 downstream scoring. After that
benchmark, its GPU also takes queued jobs. AutoRound enables compilation for
tuning; evaluation compiles dynamic MXFP4 activation quantization with
Inductor, leaving expert dispatch and routing instrumentation eager. The
aggregate reports paired deltas against reconstruction and the full stage
starts only after all pilot jobs succeed.

The supplemental routing/PPL-only pilot uses the same seed-43 calibration,
three blocks, 1,000 tuning iterations per block, and held-out evaluation
windows. It omits ARC/MMLU, writes to a separate output directory, and does
not count toward the main campaign's stage gate.

## Native SignRound VSRAQ

The experimental AutoRound feature adds router alignment to the stock
SignRound loop. It supports Qwen3.5/3.6 MoE with symmetric group-128 `W4A16`
INT4, dynamic group-32 `MXFP4`, or group-16 `NVFP4` with a calibrated
activation global scale. The matched arms are `baseline` and `vsraq`. Only the
second enables the router loss; both use the same calibration and tuning
settings. Native tuning is eager and single-device, with batch size one,
one block per group and no quantized-input propagation. Router weights stay
unquantized at their loaded precision (Transformers may load the gate in FP32).

On the validation machine, clone both branches and use the exact AutoRound
commit in [the source pin](configs/native-autoround-revision.txt):

```bash
git clone -b mxfp4_exp https://github.com/WeiweiZhang1/vsraq.git
git clone -b feature/vsraq-signround https://github.com/WeiweiZhang1/auto-round.git auto-round-vsraq
git -C auto-round-vsraq checkout --detach "$(cat vsraq/configs/native-autoround-revision.txt)"
python -m pip install -e ./auto-round-vsraq -e ./vsraq \
  'transformers>=5.12,<6' 'compressed-tensors>=0.15,<0.17' \
  'datasets>=3,<5' 'accelerate>=1.0' 'lm-eval==0.4.11'
cd vsraq
```

Do not install this repo's `packed`, `quantize`, or `all` extra for this native
setup: those extras pin the upstream AutoRound revision used by the legacy
harness. Use a fresh environment if both recipes are needed.

Prepare the local model and reasoning calibration inputs as described above.
Edit their paths in [the packed recipe](configs/qwen36_native_packed.yaml).
For a three-block export pair on one healthy visible device, repeat the
following with `SCHEME=W4A16`, `MXFP4`, or `NVFP4`:

```bash
SCHEME=MXFP4
for method in baseline vsraq; do
  output="outputs/native-packed/$SCHEME/$method"
  python -m vsraq.packed_mxfp4 export configs/qwen36_native_packed.yaml \
    --seed 43 --scheme "$SCHEME" --method "$method" --blocks 0 19 39 \
    --output "$output"
  python -m vsraq.packed_mxfp4 verify "$output" --scheme "$SCHEME"
done
```

The module name is retained for compatibility; `--scheme` selects the packed
format. Omitting `--blocks` exports all eligible text blocks. To run fake
quantization instead, copy a single-run fake config and set
`objective_backend: native`, `compile_quantization: false`, `scheme`, and
`group_size` (128, 32, or 16 respectively). Disable `compile_evaluation` for
the matched recipe and choose a fresh `output_dir`. Generate `--method fp`
first, then run `baseline` and `vsraq` with the same config using
`python -m vsraq.fake_quant_validation`. Keep the prior legacy results separate.
Packing verifies on-disk tensors, not the runtime's kernel or activation
precision. For B200 W4A4 claims verify both dense and routed-expert dispatch.

## Packed W4A4 MXFP4 on B200

Use the [B200 recipe](configs/qwen36_b200_mxfp4.yaml) to compare standard
AutoRound (`baseline`) against AutoRound plus router alignment (`vsraq`).
Unlike the fake-quantization runner, this exports compressed-tensors
`mxfp4-pack-quantized` checkpoints with packed E2M1 weights and dynamic
group-32 MXFP4 activation metadata. Router and non-target layers remain BF16.

1. In a quantization environment, install `pip install -e '.[packed]'` with a
   PyTorch build that supports SM100. Set `base.model` to your local Qwen
   checkpoint. Copy the validated `seed-*/calibration.pt` and
   `seed-*/calibration.json` artifacts into `base.reasoning_data_dir`, or
   point `base.reasoning_arrow` at the local GSM8K test Arrow file and prepare
   calibration with the pinned sources:

   ```bash
   python -m vsraq.reasoning_data configs/qwen36_b200_mxfp4.yaml configs/qwen36_reasoning_sources.yaml
   ```

2. Export a matched pilot pair (repeat with seeds 42 and 44). Omit `--blocks`
   to quantize all text decoder blocks. Keep export and evaluation in
   separate processes; output directories must be new.

   ```bash
   for method in baseline vsraq; do
     python -m vsraq.packed_mxfp4 export configs/qwen36_b200_mxfp4.yaml \
       --seed 43 --method "$method" --blocks 0 19 39 \
       --output "outputs/b200-seed43-$method"
   done
   ```

3. In an SM100-enabled vLLM environment, install this package and
   `lm-eval==0.4.11`. Use a vLLM build that supports native compressed-tensors
   W4A4 MXFP4 for both linear and routed MoE layers; older builds may load
   MXFP4 weights but use W4A16 Marlin for experts. Run a small smoke first:

   ```bash
   python -m vsraq.packed_mxfp4 eval outputs/b200-seed43-baseline \
     --limit 5 --output outputs/b200-seed43-baseline-smoke.json \
     2>&1 | tee outputs/b200-seed43-baseline-runtime.log
   ```

   Check runtime logs and, if necessary, profile to confirm **FP4
   activations and FP4 weights** on the quantized linear and expert
   projections. For recent vLLM builds, `Using CutlassExpertsMxfp4 for MXFP4
   MoE` identifies the native expert path. Do not count Marlin W4A16,
   FP8-activation, or emulated kernels as W4A4. The checkpoint audit checks
   on-disk tensors and metadata, not what kernels vLLM actually dispatches.
   After the smoke passes, remove `--limit`, use a fresh JSON result path for
   each method, and score the original checkpoint in the same vLLM
   environment with `--bf16`. Use the same `--tp` and batch settings for all
   runs. Scores are zero-shot ARC-Challenge normalized accuracy and MMLU
   accuracy. The packed workflow is separate from the held-out routing/PPL
   pilot; it does not produce those metrics.

## Calibration data

Build the 512-example equal-quota mixture described by the paper:

```bash
vsraq-calibration build --output data/nvidia_reasoning_512.jsonl --samples 512 --seed 42
```

The command streams OpenCodeReasoning, OpenScienceReasoning-2, and
OpenMathReasoning, performs deterministic per-source reservoir sampling, and
writes a provenance manifest next to the JSONL. Dataset schemas can evolve; the
normalizer records source row identifiers and fails if a source cannot supply
its quota.

## Quantization

```bash
vsraq-quantize run configs/solar_w4a16.yaml
vsraq-quantize run configs/solar_nvfp4.yaml
vsraq-quantize run configs/nemotron_nvfp4.yaml
```

Set `method` to `baseline`, `topk`, or `vsraq` for the paper ablations. Change
model IDs in the YAML if the publisher uses a different canonical repository.
Router names and model top-k values are inferred from common Transformers MoE
attributes; set `vsraq.top_k` and `vsraq.router_patterns` when remote model code
uses custom names. Set `strict_router_discovery: true` while validating a new
model so an unmatched routed block fails visibly.

AutoRound versions differ significantly. VSRAQ subclasses the iterative
quantizer because released versions do not expose a general auxiliary-loss
callback. If an upstream release changes the private block-loop API, pin a
supported release and run the adapter tests before a large job.

## Evaluation

Likelihood tasks from the paper:

```bash
vsraq-evaluate run \
  --model outputs/solar-open-100b-w4a16-vsraq \
  --category likelihood \
  --output outputs/solar-w4a16/eval.json
```

Generation tasks:

```bash
vsraq-evaluate run --model MODEL --category generation --output outputs/generation.json
```

The paper used lm-evaluation-harness 0.4.11, greedy generation, and an 8192-token
thinking budget for MMLU-Pro and GPQA-Diamond. Harness task aliases and generation
arguments can change, so inspect `lm-eval --tasks list` and pass the matching
task/config options for the pinned environment. Exact paper numbers are targets,
not automated assertions.

Routing consistency:

```bash
vsraq-routing-eval run configs/routing_eval.yaml
```

This writes per-layer and overall top-k Jaccard agreement to JSON and CSV. For an
exact Figure 1 reproduction, point the config at the paper's four
Nemotron-Post-Training-Dataset-v2 subsets and process 616,759 valid tokens.

## Reported targets

| Model / precision | Method | PPL | Generation avg. | Likelihood MC avg. |
|---|---:|---:|---:|---:|
| Solar W4A16 | AutoRound | 7.12 | 72.19 | 76.44 |
| Solar W4A16 | TopK-MSE | 6.87 | 71.66 | 76.72 |
| Solar W4A16 | VSRAQ | **6.81** | **73.22** | **76.76** |
| Solar NVFP4 | AutoRound | 7.22 | 61.78 | 75.59 |
| Solar NVFP4 | VSRAQ | **6.90** | **64.43** | **75.63** |
| Nemotron NVFP4 | AutoRound | 10.79 | 69.10 | 69.96 |
| Nemotron NVFP4 | VSRAQ | **10.70** | **70.92** | **70.18** |

Do not label these as reproduced until the corresponding local artifacts and
manifests exist. The [local Qwen INT4 pilot](docs/PAPER_NOTES.md#local-results-qwen36-w4a16-int4)
is a separate experiment, not a Solar W4A16 reproduction.

## Reproducibility notes

- The paper does not specify exact dataset revisions, sampling seed, all
  AutoRound settings, exporter revisions, or exact model repository IDs. This
  repository uses seed 42 and records the resolved configuration/environment.
- Router hooks capture the raw router-module output. If a model applies routing
  corrections outside that module, provide a matching module pattern or adapter.
- Quantization produces no VSRAQ inference modules: all hooks and auxiliary
  objectives exist only during calibration, so exported inference has no VSRAQ
  overhead.

## Repository layout

- `src/vsraq/losses.py`: paper equations and differentiable loss breakdown.
- `src/vsraq/autoround.py`: external AutoRound configuration and optimization adapter.
- `src/vsraq/routers.py` and `metrics.py`: router capture and top-k agreement.
- `configs/`: paper model/precision recipes; `tests/`: CPU correctness suite.
- `docs/PAPER_NOTES.md`: equation mapping and explicit reproduction decisions.

## License

Apache-2.0. See [LICENSE](LICENSE).
