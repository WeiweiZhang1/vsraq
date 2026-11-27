import pytest
import torch
from torch.utils.data import DataLoader

from vsraq.config import VSRAQConfig
from vsraq.fake_quant_validation import ActivationAudit, check_fake_weights, quantization_scheme, weight_probe


@pytest.mark.integration
@pytest.mark.parametrize("method", ["rtn", "baseline", "topk", "value", "structure", "vsraq"])
@pytest.mark.parametrize("scheme", ["W4A16", "MXFP4"])
def test_real_autoround_fake_quantization(method, scheme, monkeypatch, tmp_path):
    pytest.importorskip("auto_round")
    transformers = pytest.importorskip("transformers")
    from auto_round.algorithms.quantization.rtn.config import RTNConfig
    from auto_round.compressors.entry import AutoRound
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from vsraq.autoround import VSRAQAutoRoundConfig
    from vsraq.losses import VSRAQLoss

    differentiable_calls = []
    original_forward = VSRAQLoss.forward

    def record_forward(self, quant_logits, fp_logits, **kwargs):
        differentiable_calls.append(quant_logits.requires_grad and not fp_logits.requires_grad)
        return original_forward(self, quant_logits, fp_logits, **kwargs)

    monkeypatch.setattr(VSRAQLoss, "forward", record_forward)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        model = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
            vocab_size=64, hidden_size=64, intermediate_size=64, moe_intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=4, num_experts_per_tok=2,
        ))
        data = DataLoader([{"input_ids": torch.randint(0, 64, (16,))} for _ in range(2)], batch_size=1)
        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(64)}, unk_token="0")),
            unk_token="0", pad_token="0", eos_token="1",
        )
        algorithm = RTNConfig(disable_opt_rtn=True) if method == "rtn" else VSRAQAutoRoundConfig(
            mode=method, iters=2, enable_quanted_input=False,
            vsraq=VSRAQConfig(top_k=2, strict_router_discovery=True),
            progress_path=str(tmp_path / "progress.json"),
        )
        runner = AutoRound(
            model=model, tokenizer=tokenizer,
            scheme=quantization_scheme({"scheme": scheme, "group_size": 32}),
            alg_configs=[algorithm],
            dataset=data, nsamples=2, seqlen=16, batch_size=1, device_map="cpu",
            low_cpu_mem_usage=False, format="fake",
        )
        runner.post_init()
        if method != "rtn":
            assert runner.dataset is data
            assert runner.batch_size == 1
        names = [name for name, config in runner.layer_config.items() if config["bits"] == 4]
        before = {name: weight_probe(model.get_submodule(name)) for name in names}
        quantized, _ = runner.quantize()
        assert check_fake_weights(quantized, before, 32, 4, mxfp4=scheme == "MXFP4")["checked_layers"] > 0
        assert torch.isfinite(quantized(input_ids=torch.randint(0, 64, (1, 16))).logits).all()
        if scheme == "MXFP4":
            with ActivationAudit(quantized, names) as audit:
                quantized(input_ids=torch.randint(0, 64, (1, 16)))
            assert audit.summary()["observed_layers"] > 0
            assert audit.summary()["changed_layers"] > 0
        if method in ("rtn", "baseline"):
            assert not differentiable_calls
        else:
            assert len(differentiable_calls) == 2
            assert all(differentiable_calls)
        if method != "rtn":
            progress = json.loads((tmp_path / "progress.json").read_text())
            assert progress["iteration"] == 2
            assert progress["block"] == "model.layers.0"
    finally:
        torch.set_num_threads(previous_threads)
import json
