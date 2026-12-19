import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import DecisionTransformer


def make_batch(B=2, T=6):
    torch.manual_seed(0)
    return (torch.randn(B, T, 4), torch.randint(0, 4, (B, T)),
            torch.randn(B, T, 1), torch.arange(T).unsqueeze(0).expand(B, T))


def test_forward_shapes():
    m = DecisionTransformer()
    states, actions, returns, ts = make_batch()
    logits, state_pred = m(states, actions, returns, ts)
    assert logits.shape == (2, 6, 4)
    assert state_pred.shape == (2, 6, 4)


def test_causality():
    torch.manual_seed(0)
    m = DecisionTransformer().eval()
    states, actions, returns, ts = make_batch()
    with torch.no_grad():
        a, _ = m(states, actions, returns, ts)
        states2 = states.clone(); states2[:, -1] += 5.0
        b, _ = m(states2, actions, returns, ts)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_return_conditioning_changes_actions():
    torch.manual_seed(0)
    m = DecisionTransformer().eval()
    states, actions, returns, ts = make_batch()
    with torch.no_grad():
        a, _ = m(states, actions, returns, ts)
        b, _ = m(states, actions, returns + 5.0, ts)
    assert not torch.allclose(a, b)


def test_overfit_toy_trajectory():
    torch.manual_seed(0)
    m = DecisionTransformer()
    states, actions, returns, ts = make_batch()
    target = torch.randint(0, 4, (2, 6))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        logits, _ = m(states, actions, returns, ts)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), target.reshape(-1))
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_get_action_and_gradients():
    m = DecisionTransformer()
    states, actions, returns, ts = make_batch()
    assert m.get_action(states, actions, returns, ts).shape == (2,)
    logits, _ = m(states, actions, returns, ts)
    logits.sum().backward()
    assert m.state_embed.weight.grad is not None
    assert m.action_embed.weight.grad is not None
