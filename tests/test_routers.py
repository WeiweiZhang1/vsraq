import torch

from vsraq.routers import RouterCapture, discover_routers, infer_top_k


class ToyMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(4, 3, bias=False)
        self.num_experts_per_tok = 2

    def forward(self, x):
        return self.gate(x)


def test_discovery_capture_and_cleanup():
    model = ToyMoE()
    routers = discover_routers(model)
    assert list(routers) == ["gate"]
    with RouterCapture(routers, detach=False) as capture:
        output = model(torch.ones(2, 4))
    assert capture.require_single()["gate"] is output
    before = len(capture.values["gate"])
    model(torch.ones(1, 4))
    assert len(capture.values["gate"]) == before
    assert infer_top_k(model) == 2


def test_regex_override():
    model = ToyMoE()
    assert list(discover_routers(model, ("re:^gate$",))) == ["gate"]


def test_capture_cleanup_after_exception():
    model = ToyMoE()
    capture = RouterCapture(discover_routers(model), detach=True)
    try:
        with capture:
            model(torch.ones(1, 4))
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    count = len(capture.values["gate"])
    model(torch.ones(1, 4))
    assert len(capture.values["gate"]) == count
