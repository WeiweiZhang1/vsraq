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

