"""Differentiable VSRAQ objective, transcribed directly from the paper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import VSRAQConfig


@dataclass
class LossBreakdown:
    total: torch.Tensor
    router: torch.Tensor
    value: torch.Tensor
    structure: torch.Tensor
    topk: torch.Tensor
    sigmoid: torch.Tensor
    rank: torch.Tensor
    margin: torch.Tensor

    def detached(self) -> dict[str, float]:
        return {name: float(value.detach().cpu()) for name, value in vars(self).items()}


class VSRAQLoss(torch.nn.Module):
    """Compute VSRAQ over tensors shaped ``[..., experts]``.

    Rankings and selected experts always come from ``fp_logits``. A boolean
    ``token_mask`` can have any shape broadcastable to ``logits.shape[:-1]``.
    """

    def __init__(self, config: VSRAQConfig | None = None, *, include_value: bool = True) -> None:
        super().__init__()
        self.config = config or VSRAQConfig()
        self.include_value = include_value

    @staticmethod
    def _masked_mean(values: torch.Tensor, token_mask: torch.Tensor | None) -> torch.Tensor:
        if token_mask is None:
            return values.mean() if values.numel() else values.sum()
        mask = token_mask.to(device=values.device, dtype=values.dtype)
        while mask.ndim < values.ndim:
            mask = mask.unsqueeze(-1)
        mask = torch.broadcast_to(mask, values.shape)
        denominator = mask.sum().clamp_min(1.0)
        return (values * mask).sum() / denominator

    def forward(
        self,
        quant_logits: torch.Tensor,
        fp_logits: torch.Tensor,
        *,
        top_k: int | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> LossBreakdown:
        if quant_logits.shape != fp_logits.shape:
            raise ValueError(f"router logit shapes differ: {quant_logits.shape} != {fp_logits.shape}")
        if quant_logits.ndim < 1:
            raise ValueError("router logits need an expert dimension")
        experts = quant_logits.shape[-1]
        k = top_k or self.config.top_k
        if k is None:
            raise ValueError("top_k must be supplied by the model adapter or VSRAQConfig")
        if not 1 <= k <= experts:
            raise ValueError(f"top_k={k} is invalid for {experts} experts")

        fp = fp_logits.detach().to(device=quant_logits.device, dtype=torch.float32)
        quant = quant_logits.to(torch.float32)
        order = torch.argsort(fp, dim=-1, descending=True, stable=True)
        selected = order[..., :k]
        fp_top = torch.gather(fp, -1, selected)
        quant_top = torch.gather(quant, -1, selected)

        topk_per_token = (quant_top - fp_top).square().mean(dim=-1)
        topk_loss = self._masked_mean(topk_per_token, token_mask)

        fp_prob = fp_top.sigmoid()
        quant_prob = quant_top.sigmoid()
        weights = (fp_prob * (1.0 - fp_prob)).pow(self.config.gamma) + self.config.epsilon_weight
        sigmoid_per_token = (weights * (quant_prob - fp_prob).square()).mean(dim=-1)
        sigmoid_loss = self._masked_mean(sigmoid_per_token, token_mask)
        value_loss = (1.0 - self.config.alpha) * topk_loss + self.config.alpha * sigmoid_loss

        zero = quant.sum() * 0.0
        if k > 1:
            adjacent_gaps = quant_top[..., :-1] - quant_top[..., 1:]
            rank_per_token = F.softplus(self.config.rank_margin - adjacent_gaps).mean(dim=-1)
            rank_loss = self._masked_mean(rank_per_token, token_mask)
        else:
            rank_loss = zero

        b = min(self.config.boundary_experts, experts - k)
        if b > 0:
            nearby = order[..., k : k + b]
            fp_nonselected = torch.gather(fp, -1, nearby)
            quant_nonselected = torch.gather(quant, -1, nearby)
            fp_delta = fp_top[..., -1:] - fp_nonselected
            quant_delta = quant_top[..., -1:] - quant_nonselected
            margin_per_token = (quant_delta - fp_delta).square().mean(dim=-1)
            margin_loss = self._masked_mean(margin_per_token, token_mask)
        else:
            margin_loss = zero

        structure_loss = self.config.beta_rank * rank_loss + self.config.beta_margin * margin_loss
        router_loss = value_loss + structure_loss if self.include_value else structure_loss
        total = self.config.lambda_router * router_loss
        return LossBreakdown(
            total,
            router_loss,
            value_loss,
            structure_loss,
            topk_loss,
            sigmoid_loss,
            rank_loss,
            margin_loss,
        )
