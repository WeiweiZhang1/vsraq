import torch

from vsraq.config import VSRAQConfig
from vsraq.losses import VSRAQLoss
from vsraq.metrics import topk_jaccard


def test_synthetic_router_optimization_improves_agreement():
    torch.manual_seed(7)
    hidden = torch.randn(128, 8)
    teacher = torch.nn.Linear(8, 6, bias=False)
    student = torch.nn.Linear(8, 6, bias=False)
    with torch.no_grad():
        student.weight.copy_(teacher.weight + 1.5 * torch.randn_like(teacher.weight))
        fp = teacher(hidden)
        initial = topk_jaccard(fp, student(hidden), 2).mean()
    loss_fn = VSRAQLoss(VSRAQConfig(top_k=2, lambda_router=1.0, beta_rank=0.02, beta_margin=0.1))
    optimizer = torch.optim.Adam(student.parameters(), lr=0.05)
    for _ in range(120):
        optimizer.zero_grad()
        loss_fn(student(hidden), fp).total.backward()
        optimizer.step()
    final = topk_jaccard(fp, student(hidden), 2).mean()
    assert final > initial + 0.2

