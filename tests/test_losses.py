import math

import pytest
import torch
import torch.nn.functional as F

from vsraq.config import VSRAQConfig
from vsraq.losses import VSRAQLoss


def test_equations_match_hand_computation():
    fp = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    quant = torch.tensor([[2.5, 2.2, 0.7, 0.1]], requires_grad=True)
    cfg = VSRAQConfig(top_k=2, boundary_experts=1, alpha=0.3, gamma=1.0, epsilon_weight=1e-3,
                      rank_margin=0.0, beta_rank=0.01, beta_margin=0.05, lambda_router=0.1)
    got = VSRAQLoss(cfg)(quant, fp)
    expected_topk = torch.tensor([(2.5 - 3.0) ** 2, (2.2 - 2.0) ** 2]).mean()
    pfp = fp[:, :2].sigmoid()
    pq = quant[:, :2].sigmoid()
    expected_sigmoid = ((pfp * (1 - pfp) + 1e-3) * (pq - pfp).square()).mean()
    expected_rank = F.softplus(torch.tensor(-(2.5 - 2.2)))
    expected_margin = torch.tensor(((2.2 - 0.7) - (2.0 - 1.0)) ** 2)
    expected_value = 0.7 * expected_topk + 0.3 * expected_sigmoid
    expected_structure = 0.01 * expected_rank + 0.05 * expected_margin
    assert torch.allclose(got.topk, expected_topk)
    assert torch.allclose(got.sigmoid, expected_sigmoid)
    assert torch.allclose(got.rank, expected_rank)
    assert torch.allclose(got.margin, expected_margin)
    assert torch.allclose(got.total, 0.1 * (expected_value + expected_structure))
    got.total.backward()
    assert quant.grad is not None and torch.isfinite(quant.grad).all()


def test_identical_logits_have_zero_value_and_margin_but_soft_rank_penalty():
    logits = torch.tensor([[3.0, 2.0, 1.0]])
    result = VSRAQLoss(VSRAQConfig(top_k=2))(logits, logits)
    assert result.topk.item() == 0
    assert result.sigmoid.item() == 0
    assert result.margin.item() == 0
    assert result.rank.item() == pytest.approx(F.softplus(torch.tensor(-1.0)).item())


def test_rank_inversion_is_penalized_more():
    fp = torch.tensor([[3.0, 2.0, 0.0]])
    correct = VSRAQLoss(VSRAQConfig(top_k=2))(torch.tensor([[3.0, 2.0, 0.0]]), fp)
    inverted = VSRAQLoss(VSRAQConfig(top_k=2))(torch.tensor([[2.0, 3.0, 0.0]]), fp)
    assert inverted.rank > correct.rank


def test_k_one_and_no_nonselected_experts_are_safe():
    logits = torch.tensor([[[1.0], [2.0]]], requires_grad=True)
    result = VSRAQLoss(VSRAQConfig(top_k=1))(logits, logits.detach())
    assert result.rank.item() == 0
    assert result.margin.item() == 0
    assert torch.isfinite(result.total)


def test_mask_excludes_padding():
    fp = torch.tensor([[[2.0, 1.0], [2.0, 1.0]]])
    quant = torch.tensor([[[2.0, 1.0], [20.0, -20.0]]])
    result = VSRAQLoss(VSRAQConfig(top_k=1, beta_rank=0, beta_margin=0))(quant, fp, token_mask=torch.tensor([[1, 0]]))
    assert result.router.item() == 0


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"alpha": 1.1}, {"boundary_experts": -1}, {"lambda_router": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        VSRAQConfig(**kwargs)

