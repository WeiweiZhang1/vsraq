"""Export and audit packed Qwen MoE checkpoints; evaluate on Blackwell."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .config_io import autoround_source, environment_manifest, read_config, write_json
from .evaluate import score_ablations

PACKED_FORMAT = "mxfp4-pack-quantized"
PACKED_SCHEMES = {
    "W4A16": ("pack-quantized", 128, "int", ("I32",), 8, ("BF16", "F16", "F32")),
    "MXFP4": (PACKED_FORMAT, 32, "float", ("U8",), 2, ("U8", "F8_E8M0")),
    "NVFP4": ("nvfp4-pack-quantized", 16, "float", ("U8",), 2, ("F8_E4M3",)),
}
METHODS = ("baseline", "topk", "value", "structure", "vsraq")


def verify_checkpoint(checkpoint: Path, expected_layers=(), *, scheme="MXFP4", expected_gates=()) -> dict:
    from safetensors import safe_open

    if scheme not in PACKED_SCHEMES:
        raise ValueError(f"Unknown packed scheme: {scheme}")
    fmt, group_size, kind, weight_dtypes, pack_factor, scale_dtypes = PACKED_SCHEMES[scheme]
    quant = read_config(checkpoint / "config.json").get("quantization_config", {})
    groups = quant.get("config_groups", {})
    if quant.get("quant_method") != "compressed-tensors" or not groups:
        raise ValueError("Expected a compressed-tensors checkpoint")
    for group in groups.values():
        group_format = group.get("format")
        if (quant.get("format") if group_format is None else group_format) != fmt:
            raise ValueError(f"Expected {fmt} for every quantization group")
        weights = group.get("weights") or {}
        if (weights.get("num_bits"), weights.get("type"), weights.get("group_size")) != (4, kind, group_size):
            raise ValueError(f"Unexpected {scheme} weight metadata")
        act = group.get("input_activations")
        if scheme == "W4A16":
            if act or weights.get("symmetric") is not True:
                raise ValueError("W4A16 requires symmetric weights and unquantized activations")
        elif not act or (act.get("num_bits"), act.get("type"), act.get("group_size")) != (4, kind, group_size):
            raise ValueError(f"Unexpected {scheme} activation metadata")
        elif scheme == "MXFP4" and act.get("dynamic") is not True:
            raise ValueError("Expected dynamic MXFP4 activation quantization")
        elif scheme == "NVFP4" and (
            act.get("dynamic") != "local" or act.get("strategy") != "tensor_group"
            or weights.get("strategy") != "tensor_group"
        ):
            raise ValueError("Expected NVFP4 tensor-global and dynamic group scaling")

    tensors = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            names = handle.keys()
            for name in names:
                if name in tensors:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                tensor = handle.get_slice(name)
                tensors[name] = (tensor.get_dtype(), tensor.get_shape())
                if scheme == "NVFP4" and name.endswith((".input_global_scale", ".weight_global_scale")):
                    scale = handle.get_tensor(name)
                    if scale.numel() != 1 or not scale.isfinite().all() or not (scale > 0).all():
                        raise ValueError(f"Invalid NVFP4 global scale: {name}")

    packed = {key.removesuffix(".weight_packed") for key in tensors if key.endswith(".weight_packed")}
    if not packed or (expected_layers and packed != set(expected_layers)) or any(
        name.endswith((".mlp.gate", ".router")) for name in packed
    ):
        raise ValueError("Packed tensor coverage does not match the selected projections")
    for name in packed:
        dtype, shape = tensors[name + ".weight_packed"]
        scale_dtype, scale_shape = tensors.get(name + ".weight_scale", (None, None))
        if (
            dtype not in weight_dtypes or len(shape) != 2 or shape[-1] * pack_factor % group_size
            or scale_dtype not in scale_dtypes
            or scale_shape != [shape[0], shape[1] * pack_factor // group_size]
            or name + ".weight" in tensors
        ):
            raise ValueError(f"Invalid packed {scheme} weights or group scales for {name}")
        if scheme == "NVFP4" and any(
            tensors.get(f"{name}.{key}") not in (("F32", [1]), ("F32", []))
            for key in ("weight_global_scale", "input_global_scale")
        ):
            raise ValueError(f"Missing NVFP4 input or weight global scale for {name}")
        if scheme == "W4A16" and tensors.get(f"{name}.weight_shape") != ("I64", [2]):
            raise ValueError(f"Missing packed INT4 weight shape for {name}")
    if any(tensors.get(f"{gate}.weight", (None,))[0] not in ("BF16", "F32") for gate in expected_gates):
        raise ValueError("Expected unquantized BF16 or FP32 routed-expert gates")
    return {"format": fmt, "packed_layers": len(packed)}


def prepare(config: dict, method: str, *, blocks: list[int] | None, output_format: str):
    import torch
    from auto_round.compressors.entry import AutoRound
    from auto_round.modeling.fused_moe.replace_modules import materialize_model_
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    from .objective import build_objective, validate_top_k
    from .reasoning_data import load_prepared

    if method not in METHODS:
        raise ValueError(f"Unsupported export method: {method}")
    scheme = config.get("scheme", "MXFP4")
    if scheme not in PACKED_SCHEMES:
        raise ValueError(f"Unknown packed scheme: {scheme}")
    if config.get("group_size", PACKED_SCHEMES[scheme][1]) != PACKED_SCHEMES[scheme][1]:
        raise ValueError(f"Unexpected group size for packed {scheme}")
    algorithm = build_objective(config, method)
    checkpoint = Path(config["model"]).resolve(strict=True)
    train, _, calibration = load_prepared(config, checkpoint / "tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="cpu", local_files_only=True,
    )
    text_config = model.config.get_text_config()
    validate_top_k(config, model)
    use_cache = text_config.use_cache
    text_config.use_cache = False
    count = text_config.num_hidden_layers
    selected = list(range(count)) if blocks is None else blocks
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(range(count)):
        raise ValueError(f"Expected unique decoder block indices in [0, {count})")
    prefix = "model.language_model.layers."
    block_names = {f"{prefix}{index}" for index in selected}
    pattern = r"^" + re.escape(prefix) + "(" + "|".join(map(str, selected)) + ")$"
    loader = DataLoader([{"input_ids": row} for row in train], batch_size=1)
    runner = AutoRound(
        model=model, tokenizer=tokenizer, processor=processor, scheme=scheme,
        alg_configs=[algorithm],
        dataset=loader, nsamples=len(train), seqlen=config["seqlen"], batch_size=1, seed=config["seed"],
        device_map=config.get("device_map", "auto"), low_gpu_mem_usage=True, low_cpu_mem_usage=False,
        to_quant_block_names=pattern, trust_remote_code=False, disable_model_free=True,
        disable_opt_rtn=True, enable_torch_compile=config.get("compile_quantization", False),
        format=output_format,
    )
    runner.post_init()
    if runner.dataset is not loader or runner.batch_size != 1:
        raise RuntimeError("AutoRound did not preserve the prepared calibration loader")
    if {name for group in runner.quant_block_list for name in group} != block_names:
        raise RuntimeError("AutoRound did not select the requested text decoder blocks")
    expected = {name for name, spec in runner.layer_config.items() if spec.get("bits", 16) < 16}
    if not expected or any(
        not any(name.startswith(block + ".") for block in block_names)
        or name.endswith((".gate", ".router")) for name in expected
    ):
        raise RuntimeError("Unexpected projection coverage")

    model = runner.model_context.model
    materialize_model_(model)
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Checkpoint still contains unmaterialized weights")
    model.eval().requires_grad_(False)
    return runner, expected, block_names, text_config, use_cache, calibration


def export(config: dict, method: str, output: Path, *, blocks: list[int] | None = None) -> Path:
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    runner, expected, block_names, text_config, use_cache, calibration = prepare(
        config, method, blocks=blocks, output_format="llm_compressor"
    )
    scheme = config.get("scheme", "MXFP4")
    runner.output_dir = str(output)
    runner.compress_context.output_dir = str(output)
    runner.quantize()
    text_config.use_cache = use_cache
    runner.save_quantized(str(output), inplace=True)
    audit = verify_checkpoint(output, expected, scheme=scheme, expected_gates={b + ".mlp.gate" for b in block_names})
    write_json(output / "run_manifest.json", {
        "config": config, "method": method,
        "blocks": sorted(int(block.rsplit(".", 1)[1]) for block in block_names), "calibration": calibration,
        "objective_backend": config.get("objective_backend", "legacy"),
        "scheme": scheme,
        "autoround_source": autoround_source(),
        "environment": environment_manifest(), "packing_audit": audit,
    })
    return output


def evaluate(checkpoint: Path, output: Path, *, bf16: bool, tp: int, batch_size: str, limit: int | None, scheme="MXFP4"):
    import torch

    if output.exists():
        raise FileExistsError(output)
    if tp < 1 or (limit is not None and limit < 1):
        raise ValueError("Tensor parallel size and optional evaluation limit must be positive")
    if torch.cuda.device_count() < tp or any(torch.cuda.get_device_capability(i) != (10, 0) for i in range(tp)):
        raise RuntimeError("This evaluation recipe requires visible Blackwell SM100 GPUs (B200/GB200)")
    audit = None if bf16 else verify_checkpoint(checkpoint, scheme=scheme)
    if bf16 and read_config(checkpoint / "config.json").get("quantization_config"):
        raise ValueError("--bf16 requires an unquantized checkpoint")
    model_args = {
        "pretrained": str(checkpoint.resolve()), "dtype": "bfloat16", "tensor_parallel_size": tp,
        "trust_remote_code": False,
    }
    if not bf16:
        model_args["quantization"] = "compressed-tensors"
    results = score_ablations("vllm", model_args=model_args, batch_size=batch_size, limit=limit)
    write_json(output, {
        **results, "model_args": model_args, "packing_audit": audit, "limit": limit,
        "batch_size": batch_size, "environment": environment_manifest(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(tp)],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("export")
    pack.add_argument("config", type=Path)
    pack.add_argument("--method", choices=METHODS, required=True)
    pack.add_argument("--seed", type=int, required=True)
    pack.add_argument("--scheme", choices=PACKED_SCHEMES, help="Override the recipe's scheme")
    pack.add_argument("--blocks", type=int, nargs="+", help="Defaults to all text decoder blocks")
    pack.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("checkpoint", type=Path)
    check.add_argument("--scheme", choices=PACKED_SCHEMES, default="MXFP4")
    score = commands.add_parser("eval")
    score.add_argument("checkpoint", type=Path)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--bf16", action="store_true")
    score.add_argument("--tp", type=int, default=1)
    score.add_argument("--batch-size", default="auto")
    score.add_argument("--limit", type=int)
    score.add_argument("--scheme", choices=PACKED_SCHEMES, default="MXFP4")
    args = parser.parse_args()
    if args.command == "export":
        config = read_config(args.config)
        if args.seed not in config["seeds"]:
            parser.error("--seed must be listed in the configuration")
        recipe = {**config["base"], "seed": args.seed}
        if args.scheme is not None:
            recipe["scheme"] = args.scheme
        print(export(recipe, args.method, args.output, blocks=args.blocks))
    elif args.command == "verify":
        print(verify_checkpoint(args.checkpoint, scheme=args.scheme))
    else:
        evaluate(args.checkpoint, args.output, bf16=args.bf16, tp=args.tp,
                 batch_size=args.batch_size, limit=args.limit, scheme=args.scheme)


if __name__ == "__main__":
    main()
