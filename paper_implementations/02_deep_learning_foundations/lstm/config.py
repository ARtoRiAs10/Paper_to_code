"""
Configuration for LSTM.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch


@dataclass
class Config:
    name: str = "smoke"
    seed: int = 42
    device: str = "cpu"
    dtype: str = "float32"
    compile: bool = False
    dataset: str = "synthetic"
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    grad_clip: float = 1.0
    mixed_precision: bool = False
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 10
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code-lstm"
    wandb_entity: Optional[str] = None
    deterministic: bool = True
    benchmark: bool = False
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
        if self.device == "mps" and not torch.backends.mps.is_available():
            print("MPS not available, falling back to CPU")
            self.device = "cpu"
        if self.deterministic:
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = self.benchmark

    @property
    def torch_dtype(self):
        return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[self.dtype]


CONFIGS = {
    "smoke": Config(
        name="smoke",
        device="cpu",
        dataset="synthetic",
        batch_size=16,
        epochs=1,
        lr=1e-3,
        optimizer="adam",
        scheduler="none",
        weight_decay=0.0,
        log_interval=5,
        eval_interval=1,
        model_kwargs={
            "input_size": 10,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.1,
            "bidirectional": False,
            "batch_first": True,
        },
    ),

    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="synthetic",
        batch_size=32,
        epochs=10,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-5,
        mixed_precision=True,
        log_interval=10,
        eval_interval=1,
        model_kwargs={
            "input_size": 10,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "bidirectional": False,
            "batch_first": True,
        },
    ),

    "copy_task": Config(
        name="copy_task",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="copy_task",
        batch_size=32,
        epochs=50,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-5,
        mixed_precision=True,
        log_interval=20,
        eval_interval=1,
        model_kwargs={
            "input_size": 10,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.1,
            "bidirectional": False,
            "batch_first": True,
        },
    ),

    "bidirectional": Config(
        name="bidirectional",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="synthetic",
        batch_size=32,
        epochs=20,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-5,
        mixed_precision=True,
        model_kwargs={
            "input_size": 10,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "bidirectional": True,
            "batch_first": True,
        },
    ),
}


def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


def list_configs() -> list:
    return list(CONFIGS.keys())