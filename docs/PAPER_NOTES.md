# Paper-to-code mapping

Source: Hancheol Park et al., *Value-and-Structure Alignment for
Routing-Consistent Quantization of Mixture-of-Experts Models*, arXiv:2606.05688v1.

| Paper definition | Implementation |
|---|---|
| Eq. 2, block reconstruction | AutoRound upstream `_get_loss` |
| Eq. 3, total objective | `VSRAQQuantizer.quantize_block` |
| Eq. 7, TopK-MSE | `LossBreakdown.topk` |
| Eq. 9–10, sigmoid sensitivity/value loss | `LossBreakdown.sigmoid` |
| Eq. 11, combined value loss | `LossBreakdown.value` |
| Eq. 13, selected-expert rank loss | `LossBreakdown.rank` |
| Eq. 14, boundary-margin loss | `LossBreakdown.margin` |
| Eq. 15, structure loss | `LossBreakdown.structure` |
| Section 5.2, expert-selection agreement | `RoutingAgreement` |

## Reproduction decisions not fixed by the paper

- Seed: 42.
- Calibration allocation: equal quota per named source, with deterministic
  reservoir sampling inside each streaming source.
- Router tie behavior: stable descending sort for defining the full-precision
  ranking.
- Multiple routers in one scheduled block: mean their VSRAQ losses.
- Padding: exclude masked tokens from every router-loss component.
- A dense block or a block with no discovered router uses reconstruction only;
  strict discovery can be enabled while validating new model adapters.
- Best AutoRound parameters are selected using the complete reconstruction plus
  router objective, not reconstruction alone.

The paper reports model architecture names rather than canonical checkpoint
revisions and does not give exact AutoRound optimizer/export settings. Every
experiment should therefore retain its resolved YAML and generated environment
manifest before results are described as reproduced.

## Local results: Qwen3.6 W4A16 INT4

The completed 2026-11-24 pilot used Qwen3.6-35B-A3B on an A100 with symmetric
group-128 INT4 weight quantization and BF16 activations. It fake-quantized text
decoder blocks 0, 19, and 39 of 40; routers stayed BF16. The
[pilot recipe](../configs/qwen36_fake_quant_pilot.yaml) used seed 42, eight
128-token WikiText-2 training windows, and 20 tuning iterations per block.
Evaluation used eight independent WikiText-2 test windows (1,016 next-token
predictions). All four quantized methods passed the sampled weight-grid and
weight-change checks for all 2,326 target layers.

| Method | WikiText-2 PPL ↓ | Top-8 Jaccard, selected blocks ↑ | Top-8 Jaccard, all 40 blocks ↑ |
|---|---:|---:|---:|
| BF16 reference | 13.23652 | 1.00000 | 1.00000 |
| RTN (no tuning) | 13.37048 | 0.83851 | 0.85160 |
| AutoRound (reconstruction only) | 13.37965 | **0.87288** | **0.88554** |
| AutoRound + TopK-MSE | **13.33604** | 0.86191 | 0.88415 |
| AutoRound + VSRAQ (value and structure) | 13.34501 | 0.86402 | 0.88352 |

Bold marks the best quantized result per metric. Jaccard measures agreement
with the BF16 router's expert selections; the all-block average includes
unquantized blocks. The full VSRAQ arm used `lambda_router=0.1`.

**Compared with the paper:** In the matched AutoRound comparison, local VSRAQ
lowered PPL by 0.26% but reduced selected-block Jaccard by 0.89 percentage
points and all-block Jaccard by 0.20 points. TopK-MSE had the lowest quantized
PPL. The paper's [Solar W4A16 result](https://arxiv.org/html/2606.05688v1#S4.T2)
also had lower PPL with VSRAQ (7.12 to 6.81) and reported improved routing
agreement in its [separate routing evaluation](https://arxiv.org/html/2606.05688v1#S5.SS2).
The local INT4 pilot agrees on the direction of PPL, not routing. This is not a
direct replication: the checkpoint, calibration data, evaluation scope, and
quantization coverage differ.

Source: local `outputs/qwen36-w4a16-pilot/summary.csv` and per-method
`metrics.json` and `manifest.json` files in the same run directory. This is one
seed with three quantized blocks; no downstream scores or multi-seed/full-model
INT4 results were collected. The later campaign stopped during expanded MXFP4,
before either INT4 stage started.
