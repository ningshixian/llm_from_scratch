import torch
from _loader import load_drill_module

REF = "02_whiteboard/03_posttrain_rl/11_grpo_loss.py"


def test_grpo_group_adv_and_mask_zero_grad():
    mod = load_drill_module(REF)
    r = torch.tensor([[1.0, 2.0, 3.0], [0.0, 2.0, 4.0]])
    adv = mod.compute_group_advantages(r)
    assert torch.allclose(adv.mean(dim=1), torch.zeros(2), atol=1e-5)

    torch.manual_seed(0)
    logp = torch.randn(6, 5, requires_grad=True)
    old = logp.detach().clone()
    ref = logp.detach().clone() - 0.1
    rewards = torch.tensor([1.0, 0.0, 0.5, 0.2, 0.8, 1.0])
    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
    ], dtype=torch.float32)
    loss = mod.grpo_loss(logp, old, ref, rewards, mask, group_size=3, beta=0.04)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.allclose(logp.grad[mask == 0], torch.zeros_like(logp.grad[mask == 0]), atol=1e-7)

    # Verify PPO-style clipping activates when ratio > 1 + clip_eps for positive advantage
    logp_shift = torch.zeros(3, 2, requires_grad=True)
    old_shift = torch.full((3, 2), -1.0)  # exp(1.0) ≈ 2.718 > 1.2
    rew_pos = torch.tensor([1.0, 0.0, 0.0])  # sample 0 has positive advantage
    l_clip = mod.grpo_loss(logp_shift, old_shift, logp_shift.detach(), rew_pos, torch.ones(3, 2), group_size=3, beta=0.0, clip_eps=0.2)
    l_clip.backward()
    assert torch.allclose(logp_shift.grad[0], torch.zeros(2), atol=1e-6)
