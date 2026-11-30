"""Held-out, text-only W4A16, MXFP4, and NVFP4 fake-quantization ablations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import VSRAQConfig
from .config_io import autoround_source, environment_manifest, read_config, write_json
from .metrics import RoutingAgreement
from .routers import RouterCapture, discover_routers

METHODS = ("fp", "rtn", "baseline", "topk", "vsraq")
ABLATION_METHODS = (*METHODS[:-1], "value", "structure", "vsraq")


class BusyGPUError(RuntimeError):
    pass


def quantization_scheme(config: dict[str, Any]) -> dict[str, Any]:
    scheme = config.get("scheme", "W4A16")
    if scheme == "W4A16":
        if config.get("objective_backend") == "native" and config["group_size"] != 128:
            raise ValueError("Native W4A16 requires group_size=128")
        return {"bits": 4, "group_size": config["group_size"], "sym": True, "act_bits": 16, "data_type": "int"}
    if scheme == "NVFP4" and config["group_size"] == 16:
        return {
            "bits": 4, "group_size": 16, "sym": True, "data_type": "nv_fp",
            "act_bits": 4, "act_data_type": "nv_fp4_with_static_gs", "act_group_size": 16,
            "act_sym": True, "act_dynamic": True,
        }
    if scheme != "MXFP4" or config["group_size"] != 32:
        raise ValueError("Use W4A16, MXFP4 with group_size=32, or NVFP4 with group_size=16")
    return {
        "bits": 4, "group_size": 32, "sym": True, "data_type": "mx_fp",
        "act_bits": 4, "act_data_type": "mx_fp", "act_group_size": 32, "act_sym": True, "act_dynamic": True,
    }


def check_mxfp4_grid(values: torch.Tensor, shared_exponents: torch.Tensor) -> None:
    values = values.detach().float().cpu().reshape(-1, 32)
    exponents = shared_exponents.detach().float().cpu().reshape(-1, 1)
    if exponents.shape[0] != values.shape[0]:
        raise RuntimeError("MXFP4 shared-exponent/group count mismatch")
    if not torch.isfinite(values).all() or not torch.isfinite(exponents).all():
        raise RuntimeError("Non-finite MXFP4 values or shared exponents")
    if not torch.equal(exponents, exponents.round()) or (exponents.abs() > 127).any():
        raise RuntimeError("MXFP4 scales must be E8M0 power-of-two exponents")
    normalized = values / torch.pow(2.0, exponents)
    codebook = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    if not torch.isin(normalized.abs(), codebook).all():
        raise RuntimeError("Values are not on the MXFP4 E2M1 codebook with E8M0 scales")


def check_nvfp4_grid(values: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor) -> None:
    groups = values.detach().cpu().reshape(-1, 16)
    scales = scales.detach().float().cpu().reshape(-1, 1)
    global_scale = global_scale.detach().float().cpu()
    if (
        len(scales) != len(groups) or not groups.isfinite().all() or not scales.isfinite().all()
        or global_scale.numel() != 1 or not global_scale.isfinite().all() or global_scale.item() <= 0
        or (scales <= 0).any() or not torch.equal(scales, scales.to(torch.float8_e4m3fn).float())
    ):
        raise RuntimeError("Invalid NVFP4 group or global scale")
    step = scales / global_scale
    codebook = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    expected = (step.unsqueeze(-1) * codebook).to(groups.dtype).float()
    nearest = (groups.float().abs().unsqueeze(-1) - expected).abs().argmin(dim=-1)
    chosen = expected.expand(-1, 16, -1).gather(-1, nearest.unsqueeze(-1)).squeeze(-1)
    tolerance = torch.finfo(groups.dtype).eps + 4 * torch.finfo(torch.float32).eps
    if not torch.allclose(groups.float().abs(), chosen, rtol=tolerance, atol=0):
        raise RuntimeError("Values are not on the NVFP4 E2M1 grid")


class ActivationAudit(AbstractContextManager):
    """Inspect real activation Q/DQ calls once per invoked linear layer."""

    def __init__(self, model: torch.nn.Module, names: list[str], *, scheme: str = "MXFP4") -> None:
        from auto_round.wrapper import WrapperWALayer

        if scheme not in ("MXFP4", "NVFP4"):
            raise ValueError(f"No activation audit for {scheme}")
        self.scheme = scheme
        self.group_size = 16 if scheme == "NVFP4" else 32
        kinds = ("nv_fp4_with_static_gs",) if scheme == "NVFP4" else ("mx_fp", "mx_fp4")
        self.layers = {}
        self.originals = {}
        self.observed: set[str] = set()
        self.changed: set[str] = set()
        for name in names:
            wrapper = model.get_submodule(name)
            if not isinstance(wrapper, WrapperWALayer):
                raise TypeError(f"W4A4 evaluation is missing the activation wrapper for {name}")
            layer = wrapper.orig_layer
            if (
                layer.act_bits != 4 or layer.act_group_size != self.group_size or not layer.act_dynamic
                or layer.act_data_type not in kinds
            ):
                raise RuntimeError(f"{name} does not have the requested {scheme} activations")
            self.layers[name] = layer
            self.originals[name] = layer.act_quant_func

    def __enter__(self):
        for name, layer in self.layers.items():
            original = self.originals[name]

            def audit(tensor, *args, _name=name, _original=original, **kwargs):
                result = _original(tensor, *args, **kwargs)
                quantized, exponents, _ = result
                groups = min(4, quantized.numel() // self.group_size)
                if groups == 0:
                    raise RuntimeError(f"No complete activation groups observed in {_name}")
                size = groups * self.group_size
                probe = quantized.detach().reshape(-1)[:size].cpu()
                scales = exponents.reshape(-1)[:groups]
                if self.scheme == "NVFP4":
                    from auto_round.data_type.nvfp import calculate_gparam

                    tensor_max = kwargs.get("tensor_max")
                    if tensor_max is None:
                        raise RuntimeError(f"NVFP4 activation quantization lacks a calibrated global scale in {_name}")
                    check_nvfp4_grid(probe, scales, calculate_gparam(tensor_max))
                else:
                    check_mxfp4_grid(probe, scales)
                if not torch.equal(probe, tensor.detach().reshape(-1)[:size].cpu()):
                    self.changed.add(_name)
                self.observed.add(_name)
                self.layers[_name].act_quant_func = _original
                return result

            layer.act_quant_func = audit
        return self

    def __exit__(self, exc_type, exc, traceback):
        for name, layer in self.layers.items():
            layer.act_quant_func = self.originals[name]

    def summary(self) -> dict[str, Any]:
        if not self.observed or not self.changed:
            raise RuntimeError("W4A4 evaluation did not observe activation quantization changing any inputs")
        return {
            "format": "NVFP4 E2M1/E4M3" if self.scheme == "NVFP4" else "MXFP4 E2M1/E8M0",
            "registered_layers": len(self.layers),
            "observed_layers": len(self.observed), "changed_layers": len(self.changed),
            "unobserved_layers": len(self.layers) - len(self.observed),
            "groups_checked_per_observed_layer": 4, "grid_check": "passed",
        }


def compile_mxfp4_eval(model: torch.nn.Module, names: list[str]) -> None:
    compiled = {}
    for name in names:
        layer = model.get_submodule(name).orig_layer
        quantize = layer.act_quant_func
        if quantize not in compiled:
            kernel = torch.compile(quantize, backend="inductor", fullgraph=True, dynamic=True)

            def quantize_mxfp4(tensor, *, data_type, _kernel=kernel, **kwargs):
                if data_type not in ("mx_fp", "mx_fp4") or kwargs.get("bits") != 4:
                    raise ValueError(f"Expected MXFP4 activation quantization, got {data_type}")
                # AutoRound's generic alias otherwise constructs a string from a symbolic bit width.
                return _kernel(tensor, data_type="mx_fp4", **kwargs)

            compiled[quantize] = quantize_mxfp4
        layer.act_quant_func = compiled[quantize]


def validate_gpu(visible: str) -> dict[str, Any]:
    if not visible or "," in visible:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one healthy GPU UUID or index")
    result = subprocess.run(
        ["nvidia-smi", "-i", visible, "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    index, uuid, memory, utilization = [value.strip() for value in result.stdout.strip().split(",")]
    if int(index) == 7:
        raise RuntimeError("Physical GPU 7 is broken and must not be used, including through its UUID")
    if int(memory) > 64 or int(utilization) != 0:
        raise BusyGPUError(f"GPU {index} is not idle: {memory} MiB used, {utilization}% utilization")
    return {"physical_index": int(index), "uuid": uuid, "initial_memory_mib": int(memory)}


def wait_for_gpu(visible: str, *, attempts: int = 12) -> dict[str, Any]:
    for attempt in range(attempts):
        try:
            return validate_gpu(visible)
        except BusyGPUError:
            if attempt == attempts - 1:
                raise
            time.sleep(5)
    raise ValueError("attempts must be positive")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_windows(texts, tokenizer, samples: int, seqlen: int, seed: int) -> torch.Tensor:
    """Sample disjoint windows from a single split without padding or wrapping."""
    if samples < 1 or seqlen < 2:
        raise ValueError("samples must be positive and seqlen must be at least 2")
    tokens: list[int] = []
    for text in texts:
        if text.strip():
            tokens.extend(tokenizer(text + "\n\n", add_special_tokens=False)["input_ids"])
    count = len(tokens) // seqlen
    if count < samples:
        raise ValueError(f"Need {samples} disjoint windows but the split only contains {count}")
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(seed))[:samples]
    return torch.stack([torch.tensor(tokens[i * seqlen : (i + 1) * seqlen]) for i in indices.tolist()])


def causal_nll(logits: torch.Tensor, input_ids: torch.Tensor, chunk_size: int = 128) -> tuple[float, int]:
    if chunk_size < 1 or input_ids.shape[1] < 2:
        raise ValueError("chunk_size must be positive and sequences must contain at least two tokens")
    loss = torch.zeros((), device=logits.device, dtype=torch.float64)
    for start in range(0, input_ids.shape[1] - 1, chunk_size):
        end = min(start + chunk_size, input_ids.shape[1] - 1)
        targets = input_ids[:, start + 1 : end + 1].reshape(-1)
        chunk = logits[:, start:end].float().reshape(-1, logits.shape[-1])
        loss += F.cross_entropy(chunk, targets, reduction="sum").double()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite held-out language-model loss")
    return loss.item(), input_ids.shape[0] * (input_ids.shape[1] - 1)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    top_k: int,
    reference: list[dict[str, torch.Tensor]] | None = None,
    *,
    progress_path: Path | None = None,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], list[dict[str, torch.Tensor]]]:
    routers = discover_routers(model)
    if not routers:
        raise RuntimeError("No routers discovered; refusing to report an empty routing metric")
    if reference is not None and len(reference) != len(inputs):
        raise ValueError("Reference and held-out sample counts differ")
    agreement = RoutingAgreement(top_k)
    cache = []
    nll, count = 0.0, 0
    sample_metrics = []
    model.eval()
    for index, row in enumerate(inputs):
        ids = row.unsqueeze(0).to(device)
        with RouterCapture(routers, detach=True) as capture:
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        sample_nll, sample_count = causal_nll(output.logits, ids)
        nll += sample_nll
        count += sample_count
        sample_metrics.append({"sample": index, "nll": sample_nll / sample_count, "predicted_tokens": sample_count})
        current = capture.require_single()
        expected = current if reference is None else reference[index]
        if current.keys() != expected.keys():
            raise RuntimeError("Reference and quantized router names differ")
        for name, logits in current.items():
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Non-finite router logits: {name}")
            agreement.update(name, expected[name], logits)
        if reference is None:
            cache.append(dict(current))
        del output
        if progress_path is not None:
            write_json(progress_path, {
                "phase": "evaluating", "samples_completed": index + 1, "samples": len(inputs),
                "predicted_tokens": count, "updated_at": time.time(),
            })
    return {
        "nll": nll / count,
        "perplexity": math.exp(nll / count),
        "predicted_tokens": count,
        "input_tokens": inputs.numel(),
        "routing": agreement.summary(),
        "samples": sample_metrics,
    }, cache


def weight_probe(module: torch.nn.Module) -> torch.Tensor:
    weight = module.weight.detach()
    if weight.ndim != 2:
        raise ValueError("Fake-quantization validation requires matrix weights")
    rows = torch.linspace(0, weight.shape[0] - 1, min(4, weight.shape[0])).long().to(weight.device)
    return weight[rows].cpu().clone()


def check_fake_weights(
    model: torch.nn.Module, before: dict[str, torch.Tensor], group_size: int, bits: int,
    *, mxfp4: bool = False, nvfp4: bool = False,
) -> dict[str, Any]:
    """Verify actual dequantized values, not just quantizer configuration flags."""
    changed = 0
    for name, original in before.items():
        current = weight_probe(model.get_submodule(name))
        if not current.is_floating_point() or not torch.isfinite(current).all():
            raise RuntimeError(f"Invalid fake-quantized weights in {name}")
        changed += int(not torch.equal(current, original))
        if mxfp4 or nvfp4:
            wrapper = model.get_submodule(name)
            layer = getattr(wrapper, "orig_layer", wrapper)
            rows = torch.linspace(0, layer.weight.shape[0] - 1, min(4, layer.weight.shape[0])).long()
            scales = layer.scale.detach().cpu()[rows]
            if nvfp4:
                check_nvfp4_grid(current, scales, layer.weight_global_scale)
            else:
                check_mxfp4_grid(current, scales)
        for row in current:
            for group in row.split(group_size):
                if group.unique().numel() > 2**bits:
                    raise RuntimeError(f"{name} is not on a {bits}-bit groupwise grid")
    if not before or changed != len(before):
        raise RuntimeError(f"Fake-quantization coverage failure: {changed}/{len(before)} probes changed")
    return {"checked_layers": len(before), "changed_layers": changed, "rows_per_layer": 4, "grid_check": "passed"}


def run(config_path: str | Path, method: str, *, native_bf16_only: bool = False) -> Path:
    if method not in ABLATION_METHODS:
        raise ValueError(f"Unknown method: {method}")
    # Require explicit physical isolation before any CUDA initialization.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu = wait_for_gpu(visible)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    cfg = read_config(config_path)
    if native_bf16_only and not cfg.get("native_bf16_cache"):
        raise ValueError("A native BF16 cache is required for a dedicated benchmark worker")
    scheme = quantization_scheme(cfg)
    scheme_name = cfg.get("scheme", "W4A16")
    output = Path(cfg["output_dir"])
    result_path = output / method / "metrics.json"
    if result_path.exists() and not native_bf16_only:
        raise FileExistsError(f"Refusing to overwrite completed experiment: {result_path}")
    if cfg["group_size"] < 1 or cfg["iters"] < 1 or not cfg["blocks"]:
        raise ValueError("group_size, iters, and the block selection must be positive/nonempty")
    progress_path = Path(cfg["native_bf16_cache"]) / "progress.json" if native_bf16_only else (
        output / method / "progress.json"
    )
    write_json(progress_path, {"phase": "preparing", "updated_at": time.time(), "pid": os.getpid()})

    from auto_round.algorithms.quantization.rtn.config import RTNConfig
    from auto_round.compressors.entry import AutoRound
    from auto_round.modeling.fused_moe.replace_modules import materialize_model_
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    from .evaluate import cached_native_bf16, evaluate_live_model
    from .objective import build_objective, validate_top_k
    from .reasoning_data import held_out_reasoning, load_prepared, prompt_hash

    torch.set_num_threads(int(cfg.get("cpu_threads", 8)))
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_path = Path(cfg["model"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    wiki = None
    test_path = Path(cfg["test_arrow"]).resolve()
    eval_length = cfg.get("eval_seqlen", cfg["seqlen"])
    eval_seed = cfg.get("eval_seed", cfg["seed"])
    if "reasoning_data_dir" in cfg:
        train, train_path, calibration_manifest = load_prepared(cfg, model_path / "tokenizer.json")
        wiki_path, test_path = test_path, Path(cfg["reasoning_arrow"]).resolve()
        heldout = held_out_reasoning(test_path)
        prompts = {prompt_hash(question) for question, _ in heldout}
        if any(row["prompt_sha256"] in prompts for source in calibration_manifest["sources"] for row in source["rows"]):
            raise ValueError("Exact normalized prompt overlap between calibration and held-out reasoning")
        texts = (f"{question}\n{answer}" for question, answer in heldout)
        wiki = token_windows(Dataset.from_file(str(wiki_path))["text"], tokenizer,
                             cfg["eval_samples"], eval_length, eval_seed)
    else:
        train_path = Path(cfg["train_arrow"]).resolve()
        train = token_windows(Dataset.from_file(str(train_path))["text"], tokenizer,
                              cfg["train_samples"], cfg["seqlen"], cfg["seed"])
        texts = Dataset.from_file(str(test_path))["text"]
    if train_path == test_path:
        raise ValueError("Calibration and evaluation must use different dataset splits")
    test = token_windows(texts, tokenizer, cfg["eval_samples"], eval_length, eval_seed)
    train_hashes = {hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in train}
    if any(hashlib.sha256(row.numpy().tobytes()).hexdigest() in train_hashes for row in test):
        raise ValueError("Calibration/evaluation token windows overlap")
    provenance = {
        "config": cfg,
        "model_config_sha256": sha256(model_path / "config.json"),
        "model_index_sha256": sha256(model_path / "model.safetensors.index.json"),
        "tokenizer_sha256": sha256(model_path / "tokenizer.json"),
        "checkpoint_shards": [
            {"name": path.name, "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in sorted(model_path.glob("*.safetensors"))
        ],
        "train_sha256": sha256(train_path),
        "test_sha256": sha256(test_path),
        "train_tokens_sha256": hashlib.sha256(train.numpy().tobytes()).hexdigest(),
        "test_tokens_sha256": hashlib.sha256(test.numpy().tobytes()).hexdigest(),
    }
    if wiki is not None:
        provenance.update(
            wikitext_sha256=sha256(wiki_path),
            wikitext_tokens_sha256=hashlib.sha256(wiki.numpy().tobytes()).hexdigest(),
            calibration=calibration_manifest,
        )
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    native_cache = cfg.get("native_bf16_cache")
    batch_size = cfg.get("downstream_batch_size", 1)
    if native_bf16_only:
        write_json(progress_path, {"phase": "evaluating_downstream", "updated_at": time.time()})
        scores = cached_native_bf16(Path(native_cache), model_path, provenance, batch_size=batch_size)
        write_json(Path(native_cache) / "scores.json", scores)
        write_json(progress_path, {"phase": "completed", "updated_at": time.time()})
        return Path(native_cache)
    reference = None
    if method != "fp":
        reference = torch.load(output / "fp" / "reference.pt", map_location="cpu", weights_only=True)
        if reference["fingerprint"] != fingerprint:
            raise ValueError("FP reference configuration/data/checkpoint differs; use a new output directory")

    loss_cfg = VSRAQConfig.from_dict(cfg.get("vsraq"))
    if loss_cfg.top_k is None:
        raise ValueError("Set vsraq.top_k explicitly for this model")
    block_pattern = r".*layers\.(" + "|".join(str(int(index)) for index in cfg["blocks"]) + r")$"
    started = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cpu", local_files_only=True,
    )
    native_fp = method == "fp" and bool(native_cache)
    compile_quant = method != "fp" and cfg.get("compile_quantization", False)
    validate_top_k(cfg, model)
    if native_fp:
        blocks = [name for name, _ in model.named_modules()
                  if name.startswith("model.language_model.layers.") and re.fullmatch(block_pattern, name)]
        quantized_names = []
    else:
        algorithm = RTNConfig(disable_opt_rtn=True) if method == "rtn" else build_objective(
            cfg, "baseline" if method == "fp" else method, progress_path=str(progress_path)
        )
        calibration_loader = DataLoader([{"input_ids": row} for row in train], batch_size=1)
        runner = AutoRound(
            model=model, tokenizer=tokenizer, processor=processor, scheme=scheme, alg_configs=[algorithm],
            iters=0 if method == "rtn" else cfg["iters"], disable_opt_rtn=True, disable_model_free=True,
            dataset=calibration_loader, nsamples=len(train), seqlen=cfg["seqlen"], batch_size=1,
            device_map=0, low_gpu_mem_usage=True, low_cpu_mem_usage=False,
            to_quant_block_names=block_pattern, seed=cfg["seed"],
            trust_remote_code=False, format="fake", enable_torch_compile=compile_quant,
        )
        runner.post_init()
        if method != "rtn" and (runner.dataset is not calibration_loader or runner.batch_size != 1):
            raise RuntimeError("AutoRound did not preserve the explicit calibration loader and batch size")
        if compile_quant and not runner.enable_torch_compile:
            raise RuntimeError("AutoRound disabled the requested quantization compilation")
        model = runner.model_context.model
        materialize_model_(model)
        blocks = [name for group in runner.quant_block_list for name in group]
        quantized_names = [name for name, layer_cfg in runner.layer_config.items() if layer_cfg.get("bits", 16) < 16]
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("Model still contains unmaterialized checkpoint weights")
    model.eval()
    model.requires_grad_(False)
    if len(blocks) != len(cfg["blocks"]) or any(not re.fullmatch(block_pattern, name) for name in blocks):
        raise RuntimeError(f"Unexpected quantization block selection: {blocks}")
    layer_count = model.config.get_text_config().num_hidden_layers
    full_text_model = sorted(cfg["blocks"]) == list(range(layer_count))
    if (not native_fp and not quantized_names) or any(
        not any(name.startswith(block + ".") for block in blocks) for name in quantized_names
    ):
        raise RuntimeError("Quantization coverage is empty or extends outside selected blocks")
    output.joinpath(method).mkdir(parents=True, exist_ok=True)
    write_json(output / method / "manifest.json", {
        **provenance, "fingerprint": fingerprint, "method": method, "environment": environment_manifest(),
        "cuda_visible_devices": visible, "gpu": gpu, "gpu_name": torch.cuda.get_device_name(0),
        "blocks": blocks, "quantized_layers": quantized_names,
        "scope": "full-text-decoder" if full_text_model else "partial-text-decoder",
        "effective_scheme": scheme,
        "autoround_source": autoround_source(),
        "native_bf16": native_fp,
        "objective_backend": cfg.get("objective_backend", "legacy"),
        "compile_quantization": compile_quant,
        "compile_evaluation": method != "fp" and cfg.get("compile_evaluation", False),
        "full_text_model": full_text_model, "text_decoder_layers": layer_count,
        "unquantized": "routers, embeddings, lm_head, vision and unsupported/nonselected modules stay BF16",
        "effective_vsraq": {
            **loss_cfg.to_dict(),
            "alpha": 0.0 if method == "topk" else loss_cfg.alpha,
            "beta_rank": 0.0 if method in ("topk", "value") else loss_cfg.beta_rank,
            "beta_margin": 0.0 if method in ("topk", "value") else loss_cfg.beta_margin,
            "include_value": method in ("topk", "value", "vsraq"),
            "include_structure": method in ("structure", "vsraq"),
        },
        "source_hashes": {name: sha256(Path(__file__).with_name(name)) for name in (
            "fake_quant_validation.py", "autoround.py", "losses.py", "metrics.py", "reasoning_data.py", "evaluate.py",
            "objective.py",
        )},
    })
    torch.save({"train": train, "test": test, **({"wikitext": wiki} if wiki is not None else {})},
               output / method / "token_windows.pt")
    probes = {name: weight_probe(model.get_submodule(name)) for name in quantized_names}
    audit = None
    if method != "fp":
        write_json(progress_path, {"phase": "quantizing", "updated_at": time.time()})
        model, _ = runner.quantize()
        audit = check_fake_weights(
            model, probes, cfg["group_size"], 4, mxfp4=scheme_name == "MXFP4", nvfp4=scheme_name == "NVFP4"
        )
        if cfg.get("save_weights", True):
            for block in blocks:
                state = {name: tensor.detach().cpu() for name, tensor in model.get_submodule(block).state_dict().items()}
                torch.save(state, output / method / f"{block}.pt")
    model.to("cuda:0")
    if method != "fp" and cfg.get("compile_evaluation", False):
        if scheme_name != "MXFP4":
            raise ValueError("Compiled evaluation is implemented for MXFP4 activation quantization")
        compile_mxfp4_eval(model, quantized_names)
    with (
        ActivationAudit(model, quantized_names, scheme=scheme_name)
        if method != "fp" and scheme["act_bits"] == 4 else nullcontext()
    ) as activation_audit:
        metrics, cache = evaluate(
            model, test, loss_cfg.top_k, None if reference is None else reference["routers"],
            progress_path=progress_path,
        )
        if method == "fp":
            temporary = output / "fp" / "reference.pt.tmp"
            torch.save({"fingerprint": fingerprint, "routers": cache}, temporary)
            temporary.replace(output / "fp" / "reference.pt")
        if wiki is not None:
            write_json(progress_path, {"phase": "evaluating_wikitext", "updated_at": time.time()})
            wiki_nll, wiki_count = 0.0, 0
            with torch.no_grad():
                for row in wiki:
                    ids = row.unsqueeze(0).to("cuda:0")
                    nll, count = causal_nll(model(input_ids=ids, use_cache=False).logits, ids)
                    wiki_nll += nll
                    wiki_count += count
            metrics["wikitext"] = {
                "nll": wiki_nll / wiki_count, "perplexity": math.exp(wiki_nll / wiki_count),
                "predicted_tokens": wiki_count,
            }
            if not native_fp:
                write_json(progress_path, {"phase": "evaluating_downstream", "updated_at": time.time()})
                metrics["downstream"] = evaluate_live_model(model, tokenizer, batch_size=batch_size)
    metrics["fake_activation_audit"] = activation_audit.summary() if activation_audit is not None else None
    metrics.update(method=method, fingerprint=fingerprint, fake_weight_audit=audit,
                   elapsed_seconds=time.monotonic() - started,
                   peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(0))
    selected = [value for name, value in metrics["routing"]["layers"].items()
                if any(name.startswith(block + ".") for block in blocks)]
    if len(selected) != len(blocks):
        raise RuntimeError("Expected one routed MoE layer per selected decoder block")
    metrics["selected_blocks_jaccard"] = sum(selected) / len(selected)
    write_json(result_path, metrics)
    write_json(progress_path, {"phase": "completed", "updated_at": time.time(), "metrics": str(result_path)})
    if cfg.get("campaign_managed"):
        return result_path
    completed = [json.loads(path.read_text()) for path in sorted(output.glob("*/metrics.json"))]
    if any(row["fingerprint"] != fingerprint for row in completed):
        raise ValueError("Output directory contains incompatible experiments")
    write_json(output / "summary.json", completed)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "method", "perplexity", "nll", "selected_blocks_jaccard", "overall_jaccard", "predicted_tokens",
        ])
        writer.writeheader()
        for row in completed:
            writer.writerow({key: row["routing"]["overall_jaccard"] if key == "overall_jaccard" else row[key]
                             for key in writer.fieldnames})
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--method", choices=ABLATION_METHODS, required=True)
    parser.add_argument("--native-bf16-only", action="store_true")
    args = parser.parse_args()
    print(run(args.config, args.method, native_bf16_only=args.native_bf16_only), flush=True)


if __name__ == "__main__":
    main()
