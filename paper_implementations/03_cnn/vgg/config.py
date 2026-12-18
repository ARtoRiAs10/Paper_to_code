"""
Configuration for VGG.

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
    """Base configuration."""
    # Experiment identity
    name: str = "smoke"
    seed: int = 42

    # Hardware
    device: str = "cpu"              # cpu | cuda | mps
    dtype: str = "float32"           # float32 | float16 | bfloat16
    compile: bool = False            # torch.compile

    # Data
    dataset: str = "cifar10"         # cifar10 | cifar100 | imagenet
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False

    # Training
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 5e-4
    optimizer: str = "sgd"           # sgd | adamw | adam
    scheduler: str = "cosine"        # cosine | step | multistep | none
    warmup_epochs: int = 0
    grad_clip: float = 0.0           # 0 = disabled
    mixed_precision: bool = False

    # Logging / checkpointing
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 10
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code-vgg"
    wandb_entity: Optional[str] = None

    # Reproducibility
    deterministic: bool = True
    benchmark: bool = False          # cudnn.benchmark

    # Model-specific (override in subclasses)
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Validate device
        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
        if self.device == "mps" and not torch.backends.mps.is_available():
            print("MPS not available, falling back to CPU")
            self.device = "cpu"

        # Set deterministic flags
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


# ============================================================
# Predefined configurations
# ============================================================

CONFIGS = {
    # Smoke test: tiny VGG-11 on CIFAR-10, 1 epoch
    "smoke": Config(
        name="smoke",
        device="cpu",
        dataset="cifar10",
        batch_size=32,
        epochs=1,
        lr=0.01,
        optimizer="sgd",
        scheduler="none",
        weight_decay=5e-4,
        log_interval=5,
        eval_interval=1,
        model_kwargs={
            "variant": "A",        # VGG-11 (smallest)
            "num_classes": 10,
            "in_channels": 3,
            "batch_norm": False,
            "dropout": 0.5,
        },
    ),

    # Development: VGG-16 on CIFAR-10, few epochs
    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        dataset="cifar10",
        batch_size=128,
        epochs=20,
        lr=0.05,
        optimizer="sgd",
        scheduler="cosine",
        weight_decay=5e-4,
        mixed_precision=True,
        log_interval=20,
        eval_interval=1,
        model_kwargs={
            "variant": "D",        # VGG-16
            "num_classes": 10,
            "in_channels": 3,
            "batch_norm": True,    # VGG-16-BN
            "dropout": 0.5,
        },
    ),

    # CIFAR-10 full training (standard benchmark)
    "cifar10": Config(
        name="cifar10",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=200,
        lr=0.05,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=5e-4,
        mixed_precision=True,
        compile=True,
        log_interval=50,
        eval_interval=1,
        save_interval=20,
        model_kwargs={
            "variant": "D",        # VGG-16
            "num_classes": 10,
            "in_channels": 3,
            "batch_norm": True,    # VGG-16-BN works better on CIFAR
            "dropout": 0.5,
        },
    ),

    # CIFAR-100 full training
    "cifar100": Config(
        name="cifar100",
        device="cuda",
        dataset="cifar100",
        batch_size=128,
        epochs=200,
        lr=0.05,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=5e-4,
        mixed_precision=True,
        compile=True,
        log_interval=50,
        eval_interval=1,
        model_kwargs={
            "variant": "D",
            "num_classes": 100,
            "in_channels": 3,
            "batch_norm": True,
            "dropout": 0.5,
        },
    ),

    # ImageNet reproduction (paper config)
    "paper": Config(
        name="paper",
        device="cuda",
        dataset="imagenet",
        batch_size=256,
        epochs=74,                 # Paper uses 74 epochs (370k iterations)
        lr=0.01,                   # Paper: 0.01 with multistep decay
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=1e-4,
        mixed_precision=True,
        compile=True,
        use_wandb=True,
        log_interval=100,
        eval_interval=1,
        model_kwargs={
            "variant": "D",        # VGG-16 (config D)
            "num_classes": 1000,
            "in_channels": 3,
            "batch_norm": False,   # Original paper didn't use BN
            "dropout": 0.5,
        },
    ),

    # VGG-19 for comparison
    "vgg19": Config(
        name="vgg19",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=200,
        lr=0.05,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=5e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "variant": "E",        # VGG-19
            "num_classes": 10,
            "in_channels": 3,
            "batch_norm": True,
            "dropout": 0.5,
        },
    ),

    # VGG-11 (baseline)
    "vgg11": Config(
        name="vgg11",
        device="cuda",
        dataset="cifar10",
        batch_size=128,
        epochs=200,
        lr=0.05,
        optimizer="sgd",
        scheduler="multistep",
        weight_decay=5e-4,
        mixed_precision=True,
        compile=True,
        model_kwargs={
            "variant": "A",        # VGG-11
            "num_classes": 10,
            "in_channels": 3,
            "batch_norm": True,
            "dropout": 0.5,
        },
    ),
}


def get_config(name: str = "smoke") -> Config:
    """Get a config by name."""
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


def list_configs() -> list:
    return list(CONFIGS.keys())