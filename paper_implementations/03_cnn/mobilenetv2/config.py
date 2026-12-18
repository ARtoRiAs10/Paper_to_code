"""
Configuration for MobileNetV2.

Defines dataclass-based configs for different regimes:
- smoke: minimal CPU test (< 1 min)
- cifar10: CIFAR-10 training config
- imagenet: ImageNet reproduction config (paper)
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
    dataset: str = "cifar10"
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 4
    pin_memory: bool = True
    epochs: int = 1
    lr: float = 0.05
    weight_decay: float = 4e-5
    optimizer: str = "sgd"
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    grad_clip: float = 0.0
    mixed_precision: bool = False
    log_interval: int = 50
    eval_interval: int = 1
    save_interval: int = 20
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code-mobilenetv2"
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
        dataset="cifar10",
        batch_size=32,
        epochs=1,
        lr=0.05,
        optimizer="sgd",
        scheduler="none",
        weight_decay=4e-5,
        log_interval=5,
        eval_interval=1,
        model_kwargs={
            "num_classes": 10,
            "width_mult": 1.0,
            "dropout": 0.2,
        },
    ),

    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="cifar10",
        batch_size=128,
        epochs=20,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        mixed_precision=True,
        log_interval=20,
        eval_interval=1,
        model_kwargs={
            "num_classes": 10,
            "width_mult": 1.0,
            "dropout": 0.2,
        },
    ),

    "cifar10": Config(
        name="cifar10",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        mixed_precision=True,
        compile=True,
        log_interval=50,
        eval_interval=1,
        save_interval=30,
        model_kwargs={
            "num_classes": 10,
            "width_mult": 1.0,
            "dropout": 0.2,
        },
    ),

    "cifar100": Config(
        name="cifar100",
        device="cuda",
        dataset="cifar100",
        batch_size=128,
        epochs=300,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "num_classes": 100,
            "width_mult": 1.0,
            "dropout": 0.2,
        },
    ),

    "paper": Config(
        name="paper",
        device="cuda",
        dataset="imagenet",
        batch_size=256,
        epochs=300,
        lr=0.045,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        warmup_epochs=5,
        mixed_precision=True,
        compile=True,
        use_wandb=True,
        log_interval=100,
        eval_interval=1,
        model_kwargs={
            "num_classes": 1000,
            "width_mult": 1.0,
            "dropout": 0.2,
        },
    ),

    "mobilenetv2_075": Config(
        name="mobilenetv2_075",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "num_classes": 10,
            "width_mult": 0.75,
            "dropout": 0.2,
        },
    ),

    "mobilenetv2_050": Config(
        name="mobilenetv2_050",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=4e-5,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "num_classes": 10,
            "width_mult": 0.5,
            "dropout": 0.2,
        },
    ),
}


def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


def list_configs() -> list:
    return list(CONFIGS.keys())