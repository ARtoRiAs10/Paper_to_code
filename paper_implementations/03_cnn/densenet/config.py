"""
Configuration for DenseNet.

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
    lr: float = 0.1
    weight_decay: float = 1e-4
    optimizer: str = "sgd"
    scheduler: str = "multistep"
    warmup_epochs: int = 0
    grad_clip: float = 0.0
    mixed_precision: bool = False
    log_interval: int = 50
    eval_interval: int = 1
    save_interval: int = 20
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code-densenet"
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
            self.device = "mps"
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
        lr=0.1,
        optimizer="sgd",
        scheduler="none",
        weight_decay=1e-4,
        log_interval=5,
        eval_interval=1,
        model_kwargs={
            "arch": "densenet121",
            "num_classes": 10,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="cifar10",
        batch_size=128,
        epochs=20,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        log_interval=20,
        eval_interval=1,
        model_kwargs={
            "arch": "densenet121",
            "num_classes": 10,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "cifar10": Config(
        name="cifar10",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        log_interval=50,
        eval_interval=1,
        save_interval=30,
        model_kwargs={
            "arch": "densenet121",
            "num_classes": 10,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "cifar100": Config(
        name="cifar100",
        device="cuda",
        dataset="cifar100",
        batch_size=128,
        epochs=300,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "arch": "densenet121",
            "num_classes": 100,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "paper": Config(
        name="paper",
        device="cuda",
        dataset="imagenet",
        batch_size=256,
        epochs=90,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        use_wandb=True,
        log_interval=100,
        eval_interval=1,
        model_kwargs={
            "arch": "densenet121",
            "num_classes": 1000,
            "cifar_stem": False,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "densenet169": Config(
        name="densenet169",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "arch": "densenet169",
            "num_classes": 10,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),

    "densenet201": Config(
        name="densenet201",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=300,
        lr=0.1,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "arch": "densenet201",
            "num_classes": 10,
            "cifar_stem": True,
            "growth_rate": 32,
            "drop_rate": 0.0,
        },
    ),
}


def get_config(name: str = "smoke") -> Config:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


def list_configs() -> list:
    return list(CONFIGS.keys())