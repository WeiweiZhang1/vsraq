"""Compare full-precision and quantized router decisions on tokenized text."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import torch

from .config_io import write_json
from .metrics import RoutingAgreement
from .routers import RouterCapture, discover_routers, infer_top_k


@torch.inference_mode()
def evaluate_routing(
    fp_model: torch.nn.Module,
    quant_model: torch.nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    top_k: int | None = None,
    router_patterns: tuple[str, ...] = ("gate", "router"),
    device: str | torch.device = "cuda",
) -> RoutingAgreement:
    fp_routers = discover_routers(fp_model, router_patterns)
    quant_routers = discover_routers(quant_model, router_patterns)
    if not fp_routers:
        raise ValueError("No routers found in the full-precision model")
    if fp_routers.keys() != quant_routers.keys():
        raise ValueError("Router names differ between full-precision and quantized models")
    k = top_k or infer_top_k(fp_model)
    metric = RoutingAgreement(k)
    for batch in batches:
        inputs = {key: value.to(device) for key, value in batch.items()}
        fp_capture = RouterCapture(fp_routers, detach=True)
        quant_capture = RouterCapture(quant_routers, detach=True)
        with fp_capture:
            fp_model(**inputs)
        with quant_capture:
            quant_model(**inputs)
        mask = inputs.get("attention_mask")
        for name in fp_routers:
            fp_values = fp_capture.values[name]
            quant_values = quant_capture.values[name]
            if len(fp_values) != len(quant_values):
                raise RuntimeError(f"Router {name} call counts differ")
            for fp_logits, quant_logits in zip(fp_values, quant_values):
                local_mask = mask
                if local_mask is not None and fp_logits.numel() // fp_logits.shape[-1] != local_mask.numel():
                    local_mask = None
                metric.update(name, fp_logits, quant_logits, local_mask)
    return metric


def save_routing_results(metric: RoutingAgreement, output_dir: str | Path) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    summary = metric.summary()
    write_json(target / "routing_metrics.json", summary)
    with (target / "routing_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("layer", "jaccard", "tokens"))
        for layer, score in summary["layers"].items():
            writer.writerow((layer, score, metric.counts[layer]))
