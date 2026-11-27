import pytest
import torch

from vsraq.metrics import RoutingAgreement, topk_jaccard


def test_jaccard_exact_and_partial():
    fp = torch.tensor([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
    quant = torch.tensor([[3.0, 4.0, 2.0, 1.0], [4.0, 1.0, 3.0, 2.0]])
    values = topk_jaccard(fp, quant, 2)
    assert values.tolist() == pytest.approx([1.0, 1.0 / 3.0])


def test_streaming_metric():
    metric = RoutingAgreement(1)
    fp = torch.tensor([[2.0, 1.0], [2.0, 1.0]])
    metric.update("layer.0", fp, torch.tensor([[2.0, 1.0], [1.0, 2.0]]))
    assert metric.summary()["overall_jaccard"] == pytest.approx(0.5)

