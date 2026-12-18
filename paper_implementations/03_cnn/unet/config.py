"""
Configuration for U-Net.

Defines dataclass-based configs for different regimes:
- smoke: minimal CPU test (< 1 min)
- segmentation: standard segmentation training config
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
    dataset: str = "cifar10"  # For smoke test; replace with segmentation dataset
    data_dir: str = "./data"
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    grad_clip: float = 0.0
    mixed_precision: bool = False
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 10
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code-unet"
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
        dataset="cifar10",  # Dummy for smoke test
        batch_size=4,
        epochs=1,
        lr=1e-3,
        optimizer="adam",
        scheduler="none",
        weight_decay=1e-4,
        log_interval=2,
        eval_interval=1,
        model_kwargs={
            "in_channels": 3,
            "num_classes": 10,
            "bilinear": True,
            "base_channels": 32,  # Smaller for smoke test
        },
    ),

    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="cifar10",
        batch_size=8,
        epochs=10,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-4,
        mixed_precision=True,
        log_interval=10,
        eval_interval=1,
        model_kwargs={
            "in_channels": 3,
            "num_classes": 10,
            "bilinear": True,
            "base_channels": 64,
        },
    ),

    "segmentation": Config(
        name="segmentation",
        device="cuda",
        dataset="cityscapes",  # Or any segmentation dataset
        batch_size=16,
        epochs=100,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        log_interval=50,
        eval_interval=1,
        save_interval=10,
        model_kwargs={
            "in_channels": 3,
            "num_classes": 19,  # Cityscapes classes
            "bilinear": True,
            "base_channels": 64,
        },
    ),

    "unet_bilinear": Config(
        name="unet_bilinear",
        device="cuda",
        dataset="cifar10",
        batch_size=16,
        epochs=100,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "in_channels": 3,
            "num_classes": 10,
            "bilinear": True,
            "base_channels": 64,
        },
    ),

    "unet_transpose": Config(
        name="unet_transpose",
        device="cuda",
        dataset="cifar10",
        batch_size=16,
        epochs=100,
        lr=1e-3,
        optimizer="adam",
        scheduler="cosine",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "in_channels": 3,
            "num_classes": 10,
            "bilinear": False,
            "base_channels": 64,
        },
    ),
}


def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


def list_configs() -> list:
    return list(CONFIGS.keys())