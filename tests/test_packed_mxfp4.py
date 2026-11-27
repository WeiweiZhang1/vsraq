import hashlib
import os
from pathlib import Path

import pytest
import torch

from vsraq.calibration import PAPER_SOURCES
from vsraq.config_io import write_json
from vsraq.packed_mxfp4 import PACKED_FORMAT, export, verify_checkpoint


@pytest.mark.parametrize("failure", [None, "fake", "w4a16", "coverage", "scale", "dense_weight"])
def test_packed_checkpoint_audit(tmp_path, failure):
    safetensors = pytest.importorskip("safetensors.torch")
    spec = {"num_bits": 4, "type": "float", "group_size": 32}
    quantization_config = {
        "format": "fake" if failure == "fake" else PACKED_FORMAT,
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {
            "format": None,
            "weights": spec,
            "input_activations": {**spec, "dynamic": True} if failure != "w4a16" else None,
        }},
    }
    write_json(tmp_path / "config.json", {"quantization_config": quantization_config})
    weights = {
        "proj.weight_packed": torch.zeros((64, 32), dtype=torch.uint8),
        "proj.weight_scale": torch.zeros((64, 1 if failure == "scale" else 2), dtype=torch.uint8),
    }
    if failure == "dense_weight":
        weights["proj.weight"] = torch.zeros((64, 64), dtype=torch.bfloat16)
    safetensors.save_file(weights, tmp_path / "model.safetensors")
    expected = ["missing" if failure == "coverage" else "proj"]
    if failure is None:
        assert verify_checkpoint(tmp_path, expected) == {"format": PACKED_FORMAT, "packed_layers": 1}
    else:
        with pytest.raises(ValueError):
            verify_checkpoint(tmp_path, expected)


@pytest.mark.integration
def test_tiny_qwen_moe_packed_export(tmp_path):
    source = os.environ.get("VSRAQ_QWEN_CHECKPOINT")
    if not source:
        pytest.skip("Set VSRAQ_QWEN_CHECKPOINT to the local original Qwen3.6 checkpoint")
    pytest.importorskip("auto_round")
    pytest.importorskip("compressed_tensors")
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    text = cfg.text_config
    text.hidden_size = text.intermediate_size = 128
    text.moe_intermediate_size = text.shared_expert_intermediate_size = 64
    text.num_hidden_layers = 1
    text.layer_types = ["full_attention"]
    text.num_experts, text.num_experts_per_tok = 8, 2
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 32
    vision = cfg.vision_config
    vision.depth, vision.num_heads = 1, 4
    vision.hidden_size = vision.intermediate_size = vision.out_hidden_size = 128
    model = tmp_path / "source"
    AutoModelForImageTextToText.from_config(cfg).to(torch.bfloat16).save_pretrained(model)
    AutoProcessor.from_pretrained(source, local_files_only=True).save_pretrained(model)

    calibration = tmp_path / "calibration" / "seed-42"
    calibration.mkdir(parents=True)
    inputs = torch.randint(100, 300, (2, 32), generator=torch.Generator().manual_seed(42))
    torch.save(inputs, calibration / "calibration.pt")
    write_json(calibration / "calibration.json", {
        "seed": 42, "sources": [{"source": {"name": source.name}} for source in PAPER_SOURCES],
        "tokens_sha256": hashlib.sha256(inputs.numpy().tobytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(Path(model / "tokenizer.json").read_bytes()).hexdigest(),
    })
    config = {
        "model": str(model), "seed": 42, "train_samples": 2, "seqlen": 32, "iters": 1,
        "reasoning_data_dir": str(calibration.parent), "device_map": "cpu", "vsraq": {"top_k": 2},
    }
    for method in ("baseline", "vsraq"):
        packed = export(config, method, tmp_path / method)
        assert verify_checkpoint(packed)["packed_layers"] >= 24
