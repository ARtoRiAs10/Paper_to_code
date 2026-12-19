import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import (GaussianPolicy, TwinQ, soft_q_loss, soft_value_target,
                   actor_loss, soft_update, SACAgent)


def test_policy_sample_shapes_and_logprob():
    policy = GaussianPolicy(4, 2)
    obs = torch.randn(5, 4)
    act, logp = policy.sample(obs)
    assert act.shape == (5, 2)
    assert logp.shape == (5, 1)
    assert torch.isfinite(logp).all()


def test_twin_q_min():
    q = TwinQ(4, 2)
    obs = torch.randn(3, 4); act = torch.randn(3, 2)
    q1, q2 = q(obs, act)
    assert q1.shape == (3, 1) and q2.shape == (3, 1)
    assert torch.allclose(q.min_q(obs, act), torch.minimum(q1, q2))


def test_actor_loss_formula_and_entropy_effect():
    q_new = torch.tensor([[1.0], [2.0]])
    logp = torch.tensor([[0.0], [1.0]])
    l1 = actor_loss(q_new, logp, alpha=0.0)
    l2 = actor_loss(q_new, logp, alpha=0.5)
    assert torch.allclose(l1, -q_new.mean())
    assert l2.item() > l1.item()  # entropy bonus penalises low-prob actions


def test_soft_value_target():
    r = torch.tensor([1.0, 0.0])
    done = torch.tensor([0.0, 1.0])
    v = torch.tensor([2.0, 5.0])
    out = soft_value_target(r, done, v, gamma=0.9)
    assert torch.allclose(out, torch.tensor([1.0 + 0.9 * 2.0, 0.0]))


def test_soft_update_interpolation():
    online = torch.nn.Linear(2, 2)
    target = torch.nn.Linear(2, 2)
    with torch.no_grad():
        target.weight.zero_()
    soft_update(target, online, tau=0.1)
    assert torch.allclose(target.weight, online.weight * 0.1, atol=1e-6)


def test_sac_agent_update_runs():
    torch.manual_seed(0)
    agent = SACAgent()
    obs = torch.randn(4, 4); act = torch.randn(4, 2); nxt = torch.randn(4, 4)
    stats = agent.update(obs, act, torch.randn(4), nxt, torch.zeros(4))
    for v in stats.values():
        assert torch.isfinite(torch.tensor(v))
