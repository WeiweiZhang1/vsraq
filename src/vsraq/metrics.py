"""Streaming expert-selection metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def topk_jaccard(
    fp_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    top_k: int,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return one Jaccard value per valid token."""
    if fp_logits.shape != quant_logits.shape:
        raise ValueError("full-precision and quantized logits must have identical shapes")
    if not 1 <= top_k <= fp_logits.shape[-1]:
        raise ValueError("top_k is outside the expert dimension")
    fp_ids = fp_logits.topk(top_k, dim=-1).indices
    quant_ids = quant_logits.topk(top_k, dim=-1).indices
    intersection = (fp_ids.unsqueeze(-1) == quant_ids.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    union = 2 * top_k - intersection
    values = intersection.to(torch.float32) / union.to(torch.float32)
    if token_mask is not None:
        values = values[token_mask.to(device=values.device, dtype=torch.bool)]
    return values.reshape(-1)


@dataclass
class RoutingAgreement:
    top_k: int
    sums: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def update(
        self,
        layer: str,
        fp_logits: torch.Tensor,
        quant_logits: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> None:
        values = topk_jaccard(fp_logits, quant_logits, self.top_k, token_mask)
        self.sums[layer] = self.sums.get(layer, 0.0) + float(values.sum().cpu())
        self.counts[layer] = self.counts.get(layer, 0) + values.numel()

    def compute(self) -> dict[str, float]:
        return {layer: self.sums[layer] / max(self.counts[layer], 1) for layer in sorted(self.sums)}

    def summary(self) -> dict[str, object]:
        layers = self.compute()
        total_count = sum(self.counts.values())
        overall = sum(self.sums.values()) / max(total_count, 1)
        return {"top_k": self.top_k, "overall_jaccard": overall, "layers": layers, "token_count": total_count}
