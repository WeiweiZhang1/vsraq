import hashlib
import os
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from vsraq.calibration import PAPER_SOURCES
from vsraq.config_io import write_json
from vsraq.fake_quant_validation import ActivationAudit, check_fake_weights, weight_probe
from vsraq.packed_mxfp4 import PACKED_FORMAT, PACKED_SCHEMES, export, prepare, verify_checkpoint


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
@pytest.mark.parametrize("backend,scheme", [
    ("legacy", "MXFP4"), ("native", "MXFP4"), ("native", "W4A16"), ("native", "NVFP4"),
])
def test_tiny_qwen_moe_packed_export(tmp_path, backend, scheme, monkeypatch):
    source = os.environ.get("VSRAQ_QWEN_CHECKPOINT")
    if not source:
        pytest.skip("Set VSRAQ_QWEN_CHECKPOINT to the local original Qwen3.6 checkpoint")
    pytest.importorskip("auto_round")
    pytest.importorskip("compressed_tensors")
    from auto_round.algorithms.quantization.sign_round.config import SignRoundConfig
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    if backend == "native":
        import inspect

        if "vsraq_lambda" not in inspect.signature(SignRoundConfig).parameters:
            pytest.skip("Run with the native SignRound VSRAQ worktree")
        from auto_round.algorithms.quantization.sign_round import quantizer

        gradients, reconstruction_gradients, updates, captures = [], [], [], []
        original_loss = quantizer.router_loss
        reconstruction_loss = quantizer.SignRoundQuantizer._get_loss
        step = quantizer.SignRoundQuantizer._step
        capture = quantizer.capture_router

        def loss_with_probe(*args, **kwargs):
            term = original_loss(*args, **kwargs)
            term.register_hook(lambda grad: gradients.append(grad.detach().item()))
            return term

        def reconstruction_with_probe(self, *args, **kwargs):
            term = reconstruction_loss(self, *args, **kwargs)
            term.register_hook(lambda grad: reconstruction_gradients.append(grad.detach().item()))
            return term

        def step_with_probe(self, scaler, optimizer, lr_schedule):
            params = optimizer.param_groups[0]["params"]
            before = [p.detach().clone() for p in params]
            step(self, scaler, optimizer, lr_schedule)
            updates.append(torch.cat([(p.detach() - start).flatten() for p, start in zip(params, before, strict=True)]))

        def capture_with_probe(*args, **kwargs):
            captures.append(kwargs.get("reference", False))
            return capture(*args, **kwargs)

        monkeypatch.setattr(quantizer, "router_loss", loss_with_probe)
        monkeypatch.setattr(quantizer.SignRoundQuantizer, "_get_loss", reconstruction_with_probe)
        monkeypatch.setattr(quantizer.SignRoundQuantizer, "_step", step_with_probe)
        monkeypatch.setattr(quantizer, "capture_router", capture_with_probe)

    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    text = cfg.text_config
    text.hidden_size = text.intermediate_size = 128
    text.moe_intermediate_size = text.shared_expert_intermediate_size = 128
    text.num_hidden_layers = 1
    text.layer_types = ["full_attention"]
    text.num_experts, text.num_experts_per_tok = 8, 2
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 32
    vision = cfg.vision_config
    vision.depth, vision.num_heads = 1, 4
    vision.hidden_size = vision.intermediate_size = vision.out_hidden_size = 128
    model = tmp_path / "source"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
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
        "reasoning_data_dir": str(calibration.parent), "device_map": "cpu",
        "objective_backend": backend, "scheme": scheme, "vsraq": {"top_k": 2, "lambda_router": 0.1},
    }
    from safetensors.torch import load_file

    routed_gate = "model.language_model.layers.0.mlp.gate.weight"
    original_gate = load_file(model / "model.safetensors")[routed_gate]
    modes = ("fake", "packed") if backend == "native" else ("packed",)
    for mode in modes:
        if backend == "native":
            gradients.clear()
            reconstruction_gradients.clear()
            updates.clear()
            captures.clear()
        for method in ("baseline", "vsraq"):
            if mode == "fake":
                runner, names, _, _, _, _ = prepare(config, method, blocks=[0], output_format="fake")
                loaded = runner.model_context.model
                before = {name: weight_probe(loaded.get_submodule(name)) for name in names}
                route = loaded.get_parameter(routed_gate)
                assert torch.equal(route, original_gate)
                quantized, _ = runner.quantize()
                assert torch.equal(quantized.get_parameter(routed_gate), original_gate)
                audit = check_fake_weights(
                    quantized, before, PACKED_SCHEMES[scheme][1], 4,
                    mxfp4=scheme == "MXFP4", nvfp4=scheme == "NVFP4",
                )
                assert audit["checked_layers"] >= 24
                with (
                    ActivationAudit(quantized, sorted(names), scheme=scheme) if scheme != "W4A16" else nullcontext()
                ) as act, torch.no_grad():
                    held_out = inputs[:1] + 256
                    assert quantized(input_ids=held_out, use_cache=False).logits.isfinite().all()
                if act is not None:
                    assert act.summary()["grid_check"] == "passed"
            else:
                packed = export(config, method, tmp_path / method)
                assert verify_checkpoint(packed, scheme=scheme)["packed_layers"] >= 24
                gate = load_file(packed / "model.safetensors")[routed_gate]
                assert torch.equal(gate, original_gate)
            if backend == "native":
                assert len(reconstruction_gradients) == (1 if method == "baseline" else 2)
                if method == "baseline":
                    assert not gradients and not captures
                else:
                    # Normalize out AutoRound's shared scaling before backward.
                    assert gradients == [pytest.approx(0.1 * reconstruction_gradients[-1])]
                    assert captures == [True, False]
                    assert len(updates) == 2 and not torch.equal(*updates)
