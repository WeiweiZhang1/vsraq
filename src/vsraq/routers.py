"""Model-neutral router discovery and logit capture."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import AbstractContextManager
from dataclasses import dataclass
import re
from typing import Any, Iterable

import torch


def _first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, dict):
        for key in ("router_logits", "logits", "scores"):
            if key in value:
                found = _first_tensor(value[key])
                if found is not None:
                    return found
    return None


def _matches(name: str, patterns: Iterable[str]) -> bool:
    leaf = name.rsplit(".", 1)[-1].lower()
    for pattern in patterns:
        pattern = pattern.lower()
        if pattern.startswith("re:") and re.search(pattern[3:], name, re.IGNORECASE):
            return True
        if leaf == pattern or name.lower().endswith("." + pattern):
            return True
    return False


def discover_routers(
    module: torch.nn.Module,
    patterns: Iterable[str] = ("gate", "router"),
) -> OrderedDict[str, torch.nn.Module]:
    """Find likely router modules, preferring leaves over parent containers."""
    candidates: OrderedDict[str, torch.nn.Module] = OrderedDict()
    for name, child in module.named_modules():
        if name and _matches(name, patterns):
            candidates[name] = child
    leaves: OrderedDict[str, torch.nn.Module] = OrderedDict()
    for name, child in candidates.items():
        if not any(other != name and other.startswith(name + ".") for other in candidates):
            leaves[name] = child
    return leaves


def infer_top_k(module: torch.nn.Module, fallback: int | None = None) -> int:
    """Infer routed-expert count from common Hugging Face MoE attributes."""
    objects = [module, getattr(module, "config", None)]
    names = (
        "top_k",
        "num_experts_per_tok",
        "num_experts_per_token",
        "moe_top_k",
        "n_routed_experts",
    )
    for obj in objects:
        if obj is None:
            continue
        for name in names:
            value = getattr(obj, name, None)
            if isinstance(value, int) and value > 0:
                # n_routed_experts is usually the total expert count, not top-k.
                if name != "n_routed_experts":
                    return value
    if fallback is not None:
        return fallback
    raise ValueError("Could not infer top-k routing. Set vsraq.top_k explicitly.")


@dataclass
class CapturedRouter:
    name: str
    logits: list[torch.Tensor]


class RouterCapture(AbstractContextManager):
    """Capture router outputs without changing the model forward API."""

    def __init__(self, routers: dict[str, torch.nn.Module], *, detach: bool) -> None:
        self.routers = routers
        self.detach = detach
        self.values: OrderedDict[str, list[torch.Tensor]] = OrderedDict((name, []) for name in routers)
        self._handles: list[Any] = []

    def __enter__(self) -> "RouterCapture":
        for name, module in self.routers.items():
            def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any, router_name: str = name) -> None:
                logits = _first_tensor(output)
                if logits is None:
                    raise TypeError(f"Router {router_name!r} produced no tensor output")
                if self.detach:
                    logits = logits.detach().to("cpu")
                self.values[router_name].append(logits)

            self._handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear(self) -> None:
        for values in self.values.values():
            values.clear()

    def require_single(self) -> OrderedDict[str, torch.Tensor]:
        result: OrderedDict[str, torch.Tensor] = OrderedDict()
        for name, values in self.values.items():
            if len(values) != 1:
                raise RuntimeError(f"Expected router {name!r} to run once, observed {len(values)} calls")
            result[name] = values[0]
        return result

