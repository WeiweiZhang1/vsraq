"""Configuration, provenance, and JSON utilities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


def read_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")  # noqa: TRY004
    return data


def write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def environment_manifest() -> dict[str, Any]:
    packages = {}
    for name in (
        "vsraq", "auto-round", "transformers", "datasets", "lm-eval", "accelerate", "compressed-tensors", "vllm",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "packages": packages,
    }


def autoround_source() -> dict[str, Any]:
    import auto_round

    root = Path(auto_round.__file__).resolve().parent
    revision = None
    if (root.parent / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(root.parent), "rev-parse", "HEAD"], text=True
        ).strip()
    files = ("__init__.py", "wrapper.py", "algorithms/quantization/sign_round/config.py",
             "algorithms/quantization/sign_round/quantizer.py", "algorithms/quantization/sign_round/vsraq.py")
    return {
        "revision": revision,
        "module": str(root),
        "sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                   for name in files if (root / name).is_file()},
    }
