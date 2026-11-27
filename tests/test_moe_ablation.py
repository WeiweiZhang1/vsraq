import threading

import pytest
import torch

from vsraq.campaign import build_runs, execute_stage, stage_methods
from vsraq.config import VSRAQConfig
from vsraq.config_io import read_config
from vsraq.fake_quant_validation import BusyGPUError, wait_for_gpu
from vsraq.losses import VSRAQLoss
from vsraq.reasoning_data import pack_sources, prompt_hash


def test_router_objectives_decompose_without_rescaling():
    fp = torch.tensor([[2.0, 1.0, 0.0]])
    quant = torch.tensor([[1.1, 0.8, 1.0]], requires_grad=True)
    config = VSRAQConfig(top_k=2, lambda_router=0.1)
    full = VSRAQLoss(config)(quant, fp)
    structure = VSRAQLoss(config, include_value=False)(quant, fp)
    value = VSRAQLoss(VSRAQConfig(top_k=2, lambda_router=0.1, beta_rank=0, beta_margin=0))(quant, fp)
    torch.testing.assert_close(full.total, structure.total + value.total)
    gradient = torch.autograd.grad(full.total, quant, retain_graph=True)[0]
    parts = torch.autograd.grad(structure.total + value.total, quant)[0]
    torch.testing.assert_close(gradient, parts)
    assert parts[0, 2] != 0


def test_reasoning_packing_is_balanced_and_never_crosses_sources():
    sources = [
        ({"name": str(index), "prompt_field": "prompt", "answer_field": "answer"},
         [{"prompt": letter * 30, "answer": letter * 30}])
        for index, letter in enumerate("abc")
    ]

    def tokenizer(text, **_kwargs):
        return {"input_ids": [ord(char) for char in text if char != "\n"]}

    windows, provenance = pack_sources(sources, tokenizer, 8, 8, 42)
    assert windows.shape == (8, 8)
    assert [entry["windows"] for entry in provenance] == [3, 3, 2]
    assert all(row.unique().numel() == 1 for row in windows)
    assert provenance[0]["rows"][0]["prompt_sha256"] == prompt_hash("A" * 30)
    assert torch.equal(windows, pack_sources(sources, tokenizer, 8, 8, 42)[0])
    with pytest.raises(ValueError, match="did not supply"):
        pack_sources(sources, tokenizer, 8, 100, 42)


def test_two_gpu_schedule_and_stage_specific_methods(tmp_path):
    config = read_config("configs/qwen36_moe_ablation.yaml")
    runs = build_runs(config, tmp_path)
    stages = config["stages"]
    assert stage_methods(config, stages[0]) == ["fp", "rtn", "baseline", "topk", "value", "structure", "vsraq"]
    assert stage_methods(config, stages[1]) == ["fp", "baseline", "topk", "vsraq"]
    assert len(runs["full-mxfp4"][42]["blocks"]) == 40
    assignments = {5: [], 6: []}
    barrier = threading.Barrier(2)

    def worker(_stage, seed, card):
        assignments[card].append(seed)
        if seed != 44:
            barrier.wait(timeout=5)

    execute_stage("pilot-mxfp4", [42, 43, 44], worker, cards=[5, 6])
    assert assignments == {5: [42, 44], 6: [43]}


def test_gpu_wait_retries_only_busy_devices(monkeypatch):
    calls = []

    def probe(device):
        calls.append(device)
        if len(calls) < 3:
            raise BusyGPUError("busy")
        return {"physical_index": 5}

    monkeypatch.setattr("vsraq.fake_quant_validation.validate_gpu", probe)
    monkeypatch.setattr("vsraq.fake_quant_validation.time.sleep", lambda _: None)
    assert wait_for_gpu("5", attempts=3) == {"physical_index": 5}
    assert calls == ["5"] * 3
    monkeypatch.setattr("vsraq.fake_quant_validation.validate_gpu", lambda _: pytest.fail("Unexpected retry"))
    with pytest.raises(ValueError, match="positive"):
        wait_for_gpu("7", attempts=0)
