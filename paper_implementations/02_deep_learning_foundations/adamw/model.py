"""Adam (Kingma & Ba 2015) and AdamW (Loshchilov & Hutter 2019) from scratch.

Update rules:
  Adam:  m_t = b1 m_{t-1} + (1-b1) g_t ; v_t = b2 v_{t-1} + (1-b2) g_t^2
         m_hat = m_t/(1-b1^t) ; v_hat = v_t/(1-b2^t)
         theta -= lr * (m_hat/(sqrt(v_hat)+eps) + wd * theta)
  AdamW: theta -= lr * (m_hat/(sqrt(v_hat)+eps)) + lr * wd * theta  (decoupled)
"""
from __future__ import annotations
import math
from typing import Iterable

import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:  # direct script import
    from config import Config, get_config


class Adam:
    """Vanilla Adam with L2 regularization mixed into the gradient."""

    def __init__(self, params: Iterable, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, decoupled: bool = False):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decoupled = decoupled
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay and not self.decoupled:
                g = g + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            if self.weight_decay and self.decoupled:
                p.data.mul_(1 - self.lr * self.weight_decay)
            p.data.addcdiv_(m_hat, v_hat.sqrt() + self.eps, value=-self.lr)

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            else:
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter 2019)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr=lr, betas=betas, eps=eps,
                         weight_decay=weight_decay, decoupled=True)


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


def build_model(config: Config = None) -> TinyMLP:
    if config is None:
        config = get_config("smoke")
    return TinyMLP(config.model_kwargs.get("in_dim", 32),
                   config.model_kwargs.get("hidden", 64),
                   config.model_kwargs.get("out_dim", 10))


if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x = torch.randn(cfg.batch_size, 32)
    y = torch.randint(0, 10, (cfg.batch_size,))
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    print("AdamW smoke OK, loss:", float(loss))
