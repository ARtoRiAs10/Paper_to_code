"""Configuration for Adam / AdamW."""
from dataclasses import dataclass, field
from typing import Dict, Any
import torch


@dataclass
class Config:
    name: str = "smoke"
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 16
    epochs: int = 1
    lr: float = 1e-2
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        torch.manual_seed(self.seed)


CONFIGS = {
    "smoke": Config(),
    "dev": Config(name="dev", lr=1e-3, epochs=5),
    "paper": Config(name="paper", lr=1e-3, epochs=100),
}


def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config {name}")
    return CONFIGS[name]
