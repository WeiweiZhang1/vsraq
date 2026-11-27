"""Configuration shared by the standalone loss and the AutoRound adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class VSRAQConfig:
    """Hyperparameters from Table 4 and Eq. (3)--(15) of the paper."""

    top_k: int | None = None
    boundary_experts: int = 1
    alpha: float = 0.3
    gamma: float = 1.0
    epsilon_weight: float = 1e-3
    rank_margin: float = 0.0
    beta_rank: float = 0.01
    beta_margin: float = 0.05
    lambda_router: float = 0.01
    router_patterns: tuple[str, ...] = (
        "gate",
        "router",
        "gate_proj_router",
    )
    strict_router_discovery: bool = False

    def __post_init__(self) -> None:
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be positive or None")
        if self.boundary_experts < 0:
            raise ValueError("boundary_experts must be non-negative")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        for name in ("gamma", "epsilon_weight", "rank_margin", "beta_rank", "beta_margin", "lambda_router"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not self.router_patterns:
            raise ValueError("router_patterns must not be empty")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["router_patterns"] = list(self.router_patterns)
        return data

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "VSRAQConfig":
        values = dict(values or {})
        if "router_patterns" in values:
            values["router_patterns"] = tuple(values["router_patterns"])
        return cls(**values)

