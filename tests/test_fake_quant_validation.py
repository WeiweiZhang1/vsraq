from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vsraq.fake_quant_validation import (
    causal_nll,
    check_fake_weights,
    check_mxfp4_grid,
    evaluate,
    quantization_scheme,
    token_windows,
    validate_gpu,
    weight_probe,
)


def tokenizer(text, **kwargs):
    return {"input_ids": [ord(char) for char in text]}


def test_windows_are_reproducible_disjoint_and_not_padded():
    texts = ["abcdefghijklmnopqrstuvwxyz"]
    first = token_windows(texts, tokenizer, 5, 4, 42)
    assert first.shape == (5, 4)
    assert torch.equal(first, token_windows(texts, tokenizer, 5, 4, 42))
    letters = first[first != ord("\n")]
    assert letters.unique().numel() == letters.numel()
    with pytest.raises(ValueError, match="disjoint"):
        token_windows(texts, tokenizer, 20, 4, 42)


def test_causal_nll_shifts_labels_and_counts_tokens():
    logits = torch.randn(2, 5, 7)
    ids = torch.randint(0, 7, (2, 5))
    nll, count = causal_nll(logits, ids)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 7), ids[:, 1:].reshape(-1), reduction="sum")
    assert count == 8
    assert nll == pytest.approx(expected.item())
    with pytest.raises(RuntimeError, match="Non-finite"):
        causal_nll(logits * float("nan"), ids)


def test_chunked_nll_matches_unchunked_long_sequences():
    torch.manual_seed(42)
    logits = torch.randn(2, 1024, 32)
    ids = torch.randint(0, 32, (2, 1024))
    nll, count = causal_nll(logits, ids, chunk_size=37)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 32), ids[:, 1:].reshape(-1), reduction="sum")
    assert nll == pytest.approx(expected.item())
    assert count == 2046


def test_mxfp4_scheme_quantizes_both_weights_and_activations():
    scheme = quantization_scheme({"scheme": "MXFP4", "group_size": 32})
    assert scheme["bits"] == scheme["act_bits"] == 4
    assert scheme["data_type"] == scheme["act_data_type"] == "mx_fp"
    assert scheme["group_size"] == scheme["act_group_size"] == 32
    assert scheme["act_dynamic"]
    with pytest.raises(ValueError, match="group_size"):
        quantization_scheme({"scheme": "MXFP4", "group_size": 128})


def test_mxfp4_audit_rejects_int4_codewords_and_non_e8m0_scales():
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6] * 4)
    check_mxfp4_grid(values / 8, torch.tensor([-3]))
    invalid = values.clone()
    invalid[0] = 2.5
    with pytest.raises(RuntimeError, match="E2M1"):
        check_mxfp4_grid(invalid, torch.tensor([0]))
    with pytest.raises(RuntimeError, match="E8M0"):
        check_mxfp4_grid(values, torch.tensor([0.5]))


def test_evaluation_reports_sample_metrics_and_persistent_progress(tmp_path):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(4, 4)

        def forward(self, input_ids, **kwargs):
            logits = self.gate(F.one_hot(input_ids, 4).float())
            return SimpleNamespace(logits=logits)

    model = TinyModel()
    ids = torch.randint(0, 4, (3, 16))
    progress = tmp_path / "progress.json"
    metrics, reference = evaluate(model, ids, 2, device="cpu", progress_path=progress)
    repeated, _ = evaluate(model, ids, 2, reference, device="cpu")
    assert metrics["perplexity"] == repeated["perplexity"]
    assert len(metrics["samples"]) == 3
    assert metrics["predicted_tokens"] == 45
    assert metrics["routing"]["token_count"] == 48
    assert metrics["routing"]["overall_jaccard"] == 1.0
    assert '"samples_completed": 3' in progress.read_text()


def test_weight_audit_requires_changed_weights_on_low_bit_grid():
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(128, 8, bias=False))
    before = {"0": weight_probe(model[0])}
    with pytest.raises(RuntimeError, match="grid"):
        check_fake_weights(model, before, 128, 4)
    with torch.no_grad():
        weight = model[0].weight
        scale = weight.abs().amax(dim=-1, keepdim=True) / 7
        weight.copy_((weight / scale).round().clamp(-8, 7) * scale)
    assert check_fake_weights(model, before, 128, 4)["changed_layers"] == 1
    with pytest.raises(RuntimeError, match="coverage"):
        check_fake_weights(model, {"0": weight_probe(model[0])}, 128, 4)


@pytest.mark.parametrize("visible", ["", "0,2"])
def test_gpu_requires_single_explicit_device(visible):
    with pytest.raises(RuntimeError, match="one healthy"):
        validate_gpu(visible)


@pytest.mark.parametrize("status,error", [
    ("7, GPU-broken, 0, 0", "broken"),
    ("0, GPU-healthy, 2048, 0", "not idle"),
    ("0, GPU-healthy, 0, 10", "not idle"),
])
def test_gpu_rejects_broken_uuid_and_busy_cards(monkeypatch, status, error):
    monkeypatch.setattr("vsraq.fake_quant_validation.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=status))
    with pytest.raises(RuntimeError, match=error):
        validate_gpu(status.split(",")[1].strip())
