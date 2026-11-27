"""Wrappers around lm-evaluation-harness with structured output."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .config_io import write_json

PAPER_LIKELIHOOD_TASKS = (
    "arc_challenge",
    "arc_easy",
    "boolq",
    "hellaswag",
    "mmlu",
    "piqa",
    "truthfulqa_mc2",
    "winogrande",
)
PAPER_GENERATION_TASKS = ("mmlu_pro", "gpqa_diamond", "gsm8k")
ABLATION_TASKS = {"arc_challenge": "acc_norm,none", "mmlu": "acc,none"}


def evaluate_live_model(model, tokenizer, *, limit: int | None = None, batch_size: int = 1) -> dict:
    from lm_eval.models.huggingface import HFLM

    adapter = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", device="cuda", batch_size=batch_size)
    return score_ablations(adapter, limit=limit)


def score_ablations(model, *, limit=None, **kwargs) -> dict:
    from lm_eval import simple_evaluate

    result = simple_evaluate(
        model=model, tasks=list(ABLATION_TASKS), limit=limit,
        num_fewshot=0, apply_chat_template=False, log_samples=False, bootstrap_iters=0,
        **kwargs,
    )
    if result is None:
        raise RuntimeError("lm-eval returned no results")
    return {
        "scores": {name: float(result["results"][name][metric]) for name, metric in ABLATION_TASKS.items()},
        **{key: result[key] for key in ("results", "versions", "n-shot", "n-samples", "configs")},
    }


def evaluate_native_bf16(checkpoint: Path, *, batch_size: int, limit: int | None = None) -> dict:
    return score_ablations(
        "hf", model_args={
            "pretrained": str(checkpoint), "backend": "causal", "dtype": "bfloat16",
            "trust_remote_code": False,
        }, device="cuda:0", batch_size=batch_size, limit=limit,
    )


def cached_native_bf16(directory: Path, checkpoint: Path, provenance: dict, *, batch_size: int) -> dict:
    settings = {
        "checkpoint": str(checkpoint), "checkpoint_identity": {
            key: provenance[key] for key in ("model_config_sha256", "model_index_sha256", "checkpoint_shards",
                                             "tokenizer_sha256")
        },
        "batch_size": batch_size, "tasks": ABLATION_TASKS, "fewshot": 0, "chat_template": False,
        "datasets_cache": os.environ.get("HF_DATASETS_CACHE"),
        "versions": {package: importlib.metadata.version(package)
                     for package in ("lm-eval", "transformers", "datasets", "torch")},
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / f"{key}.json"
    with result.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result.exists():
            return json.loads(result.read_text())["result"]
        metrics = evaluate_native_bf16(checkpoint, batch_size=batch_size)
        write_json(result, {"settings": settings, "result": metrics})
        return metrics


def run_lm_eval(
    model: str,
    output_path: str | Path,
    *,
    tasks: Sequence[str] = PAPER_LIKELIHOOD_TASKS,
    model_args: str | None = None,
    batch_size: str = "auto",
    device: str = "cuda",
    extra_args: Sequence[str] = (),
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    resolved_model_args = model_args or f"pretrained={model},trust_remote_code=True"
    command = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        resolved_model_args,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        batch_size,
        "--device",
        device,
        "--output_path",
        str(output),
        *extra_args,
    ]
    subprocess.run(command, check=True)
    return output


def aggregate_scores(result_path: str | Path, tasks: Sequence[str]) -> float:
    with Path(result_path).open(encoding="utf-8") as handle:
        result = json.load(handle)
    scores = []
    for task in tasks:
        metrics = result["results"][task]
        candidates = ("acc_norm,none", "acc,none", "exact_match,strict-match")
        key = next((name for name in candidates if name in metrics), None)
        if key is None:
            raise KeyError(f"No supported score metric for {task}: {sorted(metrics)}")
        scores.append(float(metrics[key]))
    return sum(scores) / len(scores)
