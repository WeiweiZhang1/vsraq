"""Export and evaluate packed W4A4 MXFP4 checkpoints for the Qwen MoE study."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .config_io import environment_manifest, read_config, write_json
from .evaluate import score_ablations

PACKED_FORMAT = "mxfp4-pack-quantized"
METHODS = ("baseline", "topk", "value", "structure", "vsraq")


def verify_checkpoint(checkpoint: Path, expected_layers=()) -> dict:
    from safetensors import safe_open

    quant = read_config(checkpoint / "config.json").get("quantization_config", {})
    groups = quant.get("config_groups", {})
    if quant.get("quant_method") != "compressed-tensors" or not groups:
        raise ValueError("Expected a compressed-tensors checkpoint")
    for group in groups.values():
        group_format = group.get("format")
        if (quant.get("format") if group_format is None else group_format) != PACKED_FORMAT:
            raise ValueError("Expected packed MXFP4 for every quantization group")
        for field in ("weights", "input_activations"):
            spec = group.get(field) or {}
            if (spec.get("num_bits"), spec.get("type"), spec.get("group_size")) != (4, "float", 32):
                raise ValueError(f"{field} must use group-32 FP4")
        if not group["input_activations"].get("dynamic"):
            raise ValueError("Expected dynamic MXFP4 activation quantization")

    tensors = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            names = handle.keys()
            for name in names:
                if name in tensors:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                tensor = handle.get_slice(name)
                tensors[name] = (tensor.get_dtype(), tensor.get_shape())

    packed = {key.removesuffix(".weight_packed") for key in tensors if key.endswith(".weight_packed")}
    if not packed or (expected_layers and packed != set(expected_layers)):
        raise ValueError("Packed tensor coverage does not match the selected projections")
    for name in packed:
        dtype, shape = tensors[name + ".weight_packed"]
        scale_dtype, scale_shape = tensors.get(name + ".weight_scale", (None, None))
        if (
            dtype != "U8" or len(shape) != 2 or shape[-1] % 16
            or scale_dtype not in ("U8", "F8_E8M0")
            or scale_shape != [shape[0], shape[1] // 16]
            or name + ".weight" in tensors
        ):
            raise ValueError(f"Expected packed FP4 bytes and E8M0 group scales for {name}")
    return {"format": PACKED_FORMAT, "packed_layers": len(packed)}


def export(config: dict, method: str, output: Path, *, blocks: list[int] | None = None) -> Path:
    import torch
    from auto_round.compressors.entry import AutoRound
    from auto_round.modeling.fused_moe.replace_modules import materialize_model_
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    from .autoround import VSRAQAutoRoundConfig
    from .config import VSRAQConfig
    from .reasoning_data import load_prepared

    if method not in METHODS:
        raise ValueError(f"Unsupported export method: {method}")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    checkpoint = Path(config["model"]).resolve(strict=True)
    train, _, calibration = load_prepared(config, checkpoint / "tokenizer.json")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="cpu", local_files_only=True,
    )
    text_config = model.config.get_text_config()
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
        model=model, tokenizer=tokenizer, processor=processor, scheme="MXFP4",
        alg_configs=[VSRAQAutoRoundConfig(
            mode=method, vsraq=VSRAQConfig.from_dict(config["vsraq"]), iters=config["iters"],
            gradient_accumulate_steps=1, enable_quanted_input=False,
        )],
        dataset=loader, nsamples=len(train), seqlen=config["seqlen"], batch_size=1, seed=config["seed"],
        device_map=config.get("device_map", "auto"), low_gpu_mem_usage=True, low_cpu_mem_usage=False,
        to_quant_block_names=pattern, trust_remote_code=False, disable_model_free=True,
        disable_opt_rtn=True, enable_torch_compile=config.get("compile_quantization", False),
        format="llm_compressor",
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
    runner.output_dir = str(output)
    runner.compress_context.output_dir = str(output)
    runner.quantize()
    text_config.use_cache = use_cache
    runner.save_quantized(str(output), inplace=True)
    audit = verify_checkpoint(output, expected)
    write_json(output / "run_manifest.json", {
        "config": config, "method": method, "blocks": sorted(selected), "calibration": calibration,
        "environment": environment_manifest(), "packing_audit": audit,
    })
    return output


def evaluate(checkpoint: Path, output: Path, *, bf16: bool, tp: int, batch_size: str, limit: int | None):
    import torch

    if output.exists():
        raise FileExistsError(output)
    if tp < 1 or (limit is not None and limit < 1):
        raise ValueError("Tensor parallel size and optional evaluation limit must be positive")
    if torch.cuda.device_count() < tp or any(torch.cuda.get_device_capability(i) != (10, 0) for i in range(tp)):
        raise RuntimeError("This evaluation recipe requires visible Blackwell SM100 GPUs (B200/GB200)")
    audit = None if bf16 else verify_checkpoint(checkpoint)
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
    pack.add_argument("--blocks", type=int, nargs="+", help="Defaults to all text decoder blocks")
    pack.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("checkpoint", type=Path)
    score = commands.add_parser("eval")
    score.add_argument("checkpoint", type=Path)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--bf16", action="store_true")
    score.add_argument("--tp", type=int, default=1)
    score.add_argument("--batch-size", default="auto")
    score.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "export":
        config = read_config(args.config)
        if args.seed not in config["seeds"]:
            parser.error("--seed must be listed in the configuration")
        print(export({**config["base"], "seed": args.seed}, args.method, args.output, blocks=args.blocks))
    elif args.command == "verify":
        print(verify_checkpoint(args.checkpoint))
    else:
        evaluate(args.checkpoint, args.output, bf16=args.bf16, tp=args.tp,
                 batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
