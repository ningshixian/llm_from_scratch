import torch
from _loader import load_drill_module

REF = "02_whiteboard/03_posttrain_rl/07_ppo_clip_gae.py"


def test_compute_gae_terminal_reset():
    mod = load_drill_module(REF)
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 1.0, 1.5, 10.0])  # last value must be masked out by done=1
    dones = torch.tensor([0.0, 0.0, 1.0])
    adv, ret = mod.compute_gae(rewards, values, dones, gamma=0.9, lam=0.8)
    assert adv.shape == (3,) and ret.shape == (3,)
    g = 0.9 * 0.8
    d2 = 3.0 - 1.5
    d1 = 2.0 + 0.9 * 1.5 - 1.0
    d0 = 1.0 + 0.9 * 1.0 - 0.5
    a2 = d2
    a1 = d1 + g * a2
    a0 = d0 + g * a1
    assert torch.allclose(adv, torch.tensor([a0, a1, a2]), atol=1e-5)
    assert torch.allclose(ret, adv + values[:-1], atol=1e-5)
