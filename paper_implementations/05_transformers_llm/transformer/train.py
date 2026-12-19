#!/usr/bin/env python3
"""
Training script for Transformer.

Usage:
    python train.py --config smoke
    python train.py --config dev --wandb
    python train.py --config paper --wandb
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import Transformer, build_model


# ============================================================
# Dataset
# ============================================================

def get_dataloaders(config: Config):
    """Return (train_loader, val_loader, test_loader)."""
    # Synthetic data for smoke/test
    # Replace with actual translation dataset (IWSLT, WMT, etc.)
    from torch.utils.data import TensorDataset

    # Create synthetic sequence-to-sequence data
    # Source and target sequences with some correlation
    seq_len = config.max_seq_len
    train_size = 1000
    val_size = 200

    # Generate random sequences
    train_src = torch.randint(1, config.src_vocab_size, (train_size, seq_len))
    train_tgt = torch.randint(1, config.tgt_vocab_size, (train_size, seq_len))
    # Add some correlation: target = shifted source + noise
    train_tgt[:, 1:] = train_src[:, :-1].clone()
    train_tgt[:, 0] = 1  # BOS token

    val_src = torch.randint(1, config.src_vocab_size, (val_size, seq_len))
    val_tgt = torch.randint(1, config.tgt_vocab_size, (val_size, seq_len))
    val_tgt[:, 1:] = val_src[:, :-1].clone()
    val_tgt[:, 0] = 1

    train_data = TensorDataset(train_src, train_tgt)
    val_data = TensorDataset(val_src, val_tgt)

    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return train_loader, val_loader, val_loader  # test = val for now


# ============================================================
# Training / Evaluation loops
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, config, epoch, step_offset=0):
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for i, (src, tgt) in enumerate(loader):
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        # Shift target for teacher forcing: input is tgt[:-1], target is tgt[1:]
        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        # Forward
        with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
            logits = model(src, tgt_input)
            loss = criterion(logits, tgt_target)

        # Backward
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        # Metrics
        total_loss += loss.item() * tgt_target.numel()
        total_tokens += tgt_target.numel()

        # Logging
        step = step_offset + i
        if step % config.log_interval == 0:
            avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
            ppl = torch.exp(torch.tensor(avg_loss)).item() if avg_loss < 20 else float('inf')
            print(f"  Epoch {epoch} | Step {step} | Loss: {loss.item():.4f} | Avg Loss: {avg_loss:.4f} | PPL: {ppl:.2f}")

            if config.use_wandb:
                import wandb
                wandb.log({"train/loss": loss.item(), "train/avg_loss": avg_loss, "train/ppl": ppl, "step": step})

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    return avg_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device, config):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for src, tgt in loader:
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        tgt_input = tgt[:, :-1]
        tgt_target = tgt[:, 1:]

        with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
            logits = model(src, tgt_input)
            loss = criterion(logits, tgt_target)

        total_loss += loss.item() * tgt_target.numel()
        total_tokens += tgt_target.numel()

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    return avg_loss


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Train Transformer")
    parser.add_argument("--config", default="smoke", choices=list(__import__("config").CONFIGS.keys()),
                        help="Config name (smoke, dev, paper, base, big)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    # Load config
    config = get_config(args.config)
    if args.seed is not None:
        config.seed = args.seed
    if args.device is not None:
        config.device = args.device
    if args.wandb:
        config.use_wandb = True

    # Set seeds
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # Device
    device = torch.device(config.device)
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(config)

    # Model
    model = build_model(config).to(device)
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameters: {model.get_num_params():,}")

    # Compile (PyTorch 2.0+)
    if config.compile and hasattr(torch, "compile"):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Optimizer
    if config.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9
        )
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9
        )
    elif config.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=0.9,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    # Scheduler with warmup (Transformer paper uses warmup)
    if config.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    elif config.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.epochs // 3, gamma=0.1)
    elif config.scheduler == "transformer":
        # Transformer paper learning rate schedule
        def lr_lambda(step):
            warmup = config.warmup_epochs * len(train_loader)
            if step < warmup:
                return step / warmup
            return (warmup / step) ** 0.5
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    # Loss with label smoothing
    criterion = lambda logits, targets: transformer_loss(
        logits, targets, pad_idx=0, label_smoothing=config.label_smoothing
    )

    # WandB
    if config.use_wandb:
        import wandb
        wandb.init(project=config.wandb_project, entity=config.wandb_entity, config=vars(config))
        wandb.watch(model, log="all", log_freq=config.log_interval)

    # Checkpoint dir
    ckpt_dir = Path(config.checkpoint_dir) / config.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Resume
    start_epoch = 0
    best_loss = float('inf')
    if args.resume:
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint.get("best_loss", float('inf'))

    # Training loop
    print(f"Starting training for {config.epochs} epochs...")
    for epoch in range(start_epoch, config.epochs):
        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, config, epoch,
            step_offset=epoch * len(train_loader)
        )

        # Evaluate
        if (epoch + 1) % config.eval_interval == 0:
            val_loss = evaluate(model, val_loader, criterion, device, config)
            val_ppl = torch.exp(torch.tensor(val_loss)).item() if val_loss < 20 else float('inf')
            print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

            if config.use_wandb:
                import wandb
                wandb.log({"val/loss": val_loss, "val/ppl": val_ppl, "epoch": epoch})

            # Checkpoint
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "best_loss": best_loss,
                    "config": vars(config),
                }, ckpt_dir / "best.pt")
                print(f"  ✅ New best: {best_loss:.4f}")

        # Save periodic
        if (epoch + 1) % config.save_interval == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "best_loss": best_loss,
                "config": vars(config),
            }, ckpt_dir / f"epoch_{epoch}.pt")

        if scheduler and config.scheduler != "transformer":
            scheduler.step()
        elif scheduler and config.scheduler == "transformer":
            # Step per batch for transformer scheduler
            pass

    print(f"Training complete. Best val loss: {best_loss:.4f}")

    # Final test evaluation
    test_loss = evaluate(model, test_loader, criterion, device, config)
    test_ppl = torch.exp(torch.tensor(test_loss)).item() if test_loss < 20 else float('inf')
    print(f"Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f}")

    if config.use_wandb:
        import wandb
        wandb.log({"test/loss": test_loss, "test/ppl": test_ppl})
        wandb.finish()


# Import loss function from model
from model import transformer_loss


if __name__ == "__main__":
    main()