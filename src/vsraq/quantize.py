"""High-level quantization runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .autoround import VSRAQAutoRoundConfig, ensure_registered
from .calibration import load_jsonl_calibration
from .config import VSRAQConfig
from .config_io import environment_manifest, read_config, write_json


def run_quantization(config_path: str | Path) -> Path:
    config = read_config(config_path)
    ensure_registered()
    model_cfg = config["model"]
    run_cfg = config.get("run", {})
    quant_cfg = config.get("quantization", {})
    method = config.get("method", "vsraq")
    output = Path(config.get("output_dir", f"outputs/{method}"))
    output.mkdir(parents=True, exist_ok=True)

    vsraq_cfg = VSRAQConfig.from_dict(config.get("vsraq"))
    algorithm = VSRAQAutoRoundConfig(
        vsraq=vsraq_cfg,
        mode=method,
        iters=int(run_cfg.get("iters", 200)),
        gradient_accumulate_steps=int(run_cfg.get("gradient_accumulate_steps", 1)),
    )
    try:
        from auto_round.compressors.entry import AutoRound
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install vsraq[quantize]") from exc

    nsamples = int(run_cfg.get("nsamples", 512))
    dataset: Any = run_cfg.get("dataset", "NeelNanda/pile-10k")
    if isinstance(dataset, str) and dataset.endswith(".jsonl"):
        dataset = load_jsonl_calibration(dataset, nsamples)
    kwargs: dict[str, Any] = {
        "model": model_cfg["name_or_path"],
        "scheme": quant_cfg.get("scheme", "W4A16"),
        "alg_configs": [algorithm],
        "dataset": dataset,
        "nsamples": nsamples,
        "seqlen": int(run_cfg.get("seqlen", 2048)),
        "batch_size": int(run_cfg.get("batch_size", 1)),
        "low_gpu_mem_usage": bool(run_cfg.get("low_gpu_mem_usage", True)),
        "device_map": run_cfg.get("device_map", "auto"),
        "seed": int(run_cfg.get("seed", 42)),
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
    }
    runner = AutoRound(**kwargs)
    runner.quantize_and_save(str(output), format=quant_cfg.get("format", "auto_round"))
    write_json(output / "run_manifest.json", {"config": config, "environment": environment_manifest()})
    return output
