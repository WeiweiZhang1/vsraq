import pytest
import torch

from vsraq.config import VSRAQConfig
from vsraq.losses import VSRAQLoss
from vsraq.objective import build_objective


@pytest.mark.parametrize("top_k", [1, 2, 4])
@pytest.mark.parametrize("mask", [None, [True, False, True], [False, False, False]])
def test_native_objective_matches_legacy_loss_and_gradient(top_k, mask):
    module = pytest.importorskip("auto_round.algorithms.quantization.sign_round.vsraq")
    quantized = torch.tensor([[0.3, 0.7, 0.0, -0.5], [1.0, 0.5, 0.1, 0.0], [1.0, 3.0, 0.0, -1.0]])
    quantized.requires_grad_()
    reference = torch.tensor([[0.4, 0.4, -0.5, 0.2], [0.2, 1.0, 0.7, 0.0], [0.9, 0.5, 1.0, -1.0]])
    reference.requires_grad_()
    mask = torch.tensor(mask) if mask is not None else None
    expected = VSRAQLoss(VSRAQConfig(lambda_router=1.0))(
        quantized, reference, top_k=top_k, token_mask=mask,
    ).total
    result = module.router_loss(quantized, reference, top_k, mask)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result, quantized)[0], torch.autograd.grad(expected, quantized)[0],
    )
    assert torch.autograd.grad(result, reference, allow_unused=True)[0] is None


def test_native_mode_does_not_accept_legacy_controls():
    with pytest.raises(ValueError, match="use legacy"):
        build_objective({"objective_backend": "native", "iters": 1}, "topk")


def test_native_mode_rejects_compiled_tuning():
    with pytest.raises(ValueError, match="compile_quantization"):
        build_objective({"objective_backend": "native", "iters": 1, "compile_quantization": True}, "vsraq")
