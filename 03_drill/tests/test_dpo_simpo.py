import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/03_posttrain_rl/09_dpo_loss.py"


def test_dpo_loss_exact_formula():
    mod = load_drill_module(REF)
    c = torch.tensor([-1.0, -0.5], requires_grad=True)
    r = torch.tensor([-3.0, -2.0], requires_grad=True)
    rc = torch.tensor([-1.5, -1.0])
    rr = torch.tensor([-2.0, -1.5])
    loss, cr, rr_out = mod.compute_dpo_loss(c, r, rc, rr, beta=0.1)
    expected = -F.logsigmoid(0.1 * ((c - r) - (rc - rr))).mean()
    assert torch.allclose(loss, expected, atol=1e-6)
    assert not cr.requires_grad and not rr_out.requires_grad
    assert torch.allclose(cr, 0.1 * (c - rc).mean().detach(), atol=1e-6)
    assert torch.allclose(rr_out, 0.1 * (r - rr).mean().detach(), atol=1e-6)
    loss.backward()
    assert c.grad is not None and (c.grad < 0).all()
    assert r.grad is not None and (r.grad > 0).all()
