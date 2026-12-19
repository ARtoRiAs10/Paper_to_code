from dataclasses import dataclass, field
from typing import Dict, Any
import torch

@dataclass
class Config:
    name: str = "smoke"
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 4
    epochs: int = 1
    lr: float = 1e-2
    eps: float = 0.1
    alpha: float = 0.025
    steps: int = 5
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        torch.manual_seed(self.seed)

CONFIGS = {"smoke": Config(), "dev": Config(name="dev", epochs=10),
           "paper": Config(name="paper", epochs=50)}
def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config {name}")
    return CONFIGS[name]
