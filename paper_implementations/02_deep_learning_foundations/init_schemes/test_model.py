"""Tests for Xavier/He initialization."""
import sys
from pathlib import Path
import math
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from config import get_config
from model import (calculate_gain, xavier_uniform_, xavier_normal_,
                   kaiming_uniform_, kaiming_normal_, init_model, build_model)


def test_gains():
    assert abs(calculate_gain("tanh") - 5.0 / 3.0) < 1e-6
    assert abs(calculate_gain("relu") - math.sqrt(2.0)) < 1e-6
    assert calculate_gain("linear") == 1.0


def test_xavier_normal_variance():
    torch.manual_seed(0)
    w = torch.empty(1000, 500)
    xavier_normal_(w)
    expected = math.sqrt(2.0 / (1000 + 500))
    assert abs(w.std().item() - expected) < 0.002


def test_xavier_uniform_bounds():
    w = torch.empty(200, 100)
    xavier_uniform_(w)
    bound = math.sqrt(6.0 / (200 + 100))
    assert w.abs().max().item() <= bound + 1e-6
    assert abs(w.std().item() - bound / math.sqrt(3.0)) < 0.005


def test_kaiming_normal_variance():
    torch.manual_seed(0)
    w = torch.empty(1000, 500)
    kaiming_normal_(w, nonlinearity="relu")
    expected = math.sqrt(2.0 / 500)
    assert abs(w.std().item() - expected) < 0.003


def test_kaiming_fan_out_mode():
    w = torch.empty(500, 1000)
    kaiming_normal_(w, mode="fan_out", nonlinearity="relu")
    expected = math.sqrt(2.0 / 500)
    assert abs(w.std().item() - expected) < 0.005


def test_init_model_zero_bias_and_finite():
    net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    init_model(net, scheme="he")
    for m in net.modules():
        if isinstance(m, nn.Linear):
            assert torch.all(m.bias == 0)
            assert torch.isfinite(m.weight).all()


def test_build_model_forward():
    cfg = get_config("smoke")
    m = build_model(cfg)
    assert m(torch.randn(cfg.batch_size, 32)).shape == (cfg.batch_size, 10)
