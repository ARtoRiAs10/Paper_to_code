"""
Configuration for Transformer (Attention Is All You Need).

Defines dataclass-based configs for different regimes:
- smoke: minimal CPU test (< 1 min)
- dev: small but realistic (optional)
- paper: full reproduction config
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch


@dataclass
class Config:
    """Base configuration for Transformer."""
    # Experiment identity
    name: str = "smoke"
    seed: int = 42

    # Hardware
    device: str = "cpu"              # cpu | cuda | mps
    dtype: str = "float32"           # float32 | float16 | bfloat16
    compile: bool = False            # torch.compile

    # Data
    dataset: str = "synthetic"       # dataset name (e.g., "iwslt14", "wmt14")
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    max_seq_len: int = 128
    src_vocab_size: int = 1000
    tgt_vocab_size: int = 1000

    # Training
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"         # adamw | sgd | adam
    scheduler: str = "none"          # cosine | step | none
    warmup_epochs: int = 0
    grad_clip: float = 1.0           # gradient clipping
    mixed_precision: bool = False
    label_smoothing: float = 0.1     # label smoothing for translation

    # Logging / checkpointing
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 1
    checkpoint_dir: str = "./checkpoints"
    use_wandb: bool = False
    wandb_project: str = "paper-to-code"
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
# Predefined configurations — override as needed
# ============================================================

CONFIGS = {
    "smoke": Config(
        name="smoke",
        device="cpu",
        batch_size=16,
        epochs=1,
        log_interval=5,
        eval_interval=1,
        max_seq_len=64,
        src_vocab_size=500,
        tgt_vocab_size=500,
        model_kwargs={
            "d_model": 128,
            "num_layers": 2,
            "num_heads": 4,
            "d_ff": 512,
            "dropout": 0.1,
        },
    ),
    "dev": Config(
        name="dev",
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,
        epochs=10,
        mixed_precision=True,
        max_seq_len=128,
        src_vocab_size=10000,
        tgt_vocab_size=10000,
        model_kwargs={
            "d_model": 256,
            "num_layers": 4,
            "num_heads": 8,
            "d_ff": 1024,
            "dropout": 0.1,
        },
    ),
    "paper": Config(
        name="paper",
        device="cuda",
        batch_size=4096,  # tokens per batch
        epochs=12,
        mixed_precision=True,
        compile=True,
        use_wandb=True,
        max_seq_len=512,
        src_vocab_size=32000,
        tgt_vocab_size=32000,
        lr=1e-4,
        warmup_epochs=4,
        label_smoothing=0.1,
        model_kwargs={
            "d_model": 512,
            "num_layers": 6,
            "num_heads": 8,
            "d_ff": 2048,
            "dropout": 0.1,
        },
    ),
    "base": Config(
        name="base",
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=64,
        epochs=20,
        max_seq_len=256,
        src_vocab_size=32000,
        tgt_vocab_size=32000,
        model_kwargs={
            "d_model": 512,
            "num_layers": 6,
            "num_heads": 8,
            "d_ff": 2048,
            "dropout": 0.1,
        },
    ),
    "big": Config(
        name="big",
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,
        epochs=20,
        max_seq_len=512,
        src_vocab_size=32000,
        tgt_vocab_size=32000,
        model_kwargs={
            "d_model": 1024,
            "num_layers": 6,
            "num_heads": 16,
            "d_ff": 4096,
            "dropout": 0.3,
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
