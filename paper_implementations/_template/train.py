#!/usr/bin/env python3
"""
Training script for {{SLUG}}.

Usage:
    python train.py --config smoke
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
from model import {{MODEL_CLASS}, build_model


# ============================================================
# Dataset (replace with actual dataset)
# ============================================================

def get_dataloaders(config: Config):
    """Return (train_loader, val_loader, test_loader)."""
    # ---- REPLACE with actual dataset loading ----
    # Example: CIFAR-10, WikiText-2, Cora, etc.
    from torch.utils.data import TensorDataset

    # Synthetic data for smoke test
    train_data = TensorDataset(
        torch.randn(1000, 10),
        torch.randint(0, 10, (1000,))
    )
    val_data = TensorDataset(
        torch.randn(200, 10),
        torch.randint(0, 10, (200,))
    )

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
    correct = 0
    total = 0

    for i, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Forward
        with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        # Backward
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        # Metrics
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

        # Logging
        step = step_offset + i
        if step % config.log_interval == 0:
            acc = 100.0 * correct / total
            print(f"  Epoch {epoch} | Step {step} | Loss: {loss.item():.4f} | Acc: {acc:.2f}%")

            # WandB logging
            if config.use_wandb:
                import wandb
                wandb.log({"train/loss": loss.item(), "train/acc": acc, "step": step})

    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device, config):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=f"Train {{MODEL_CLASS}}")
    parser.add_argument("--config", default="smoke", choices=list(__import__("config").CONFIGS.keys()),
                        help="Config name (smoke, dev, paper)")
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
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    elif config.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9, weight_decay=config.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    # Scheduler
    if config.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    elif config.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.epochs // 3, gamma=0.1)
    else:
        scheduler = None

    # Loss
    criterion = nn.CrossEntropyLoss()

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
    best_acc = 0.0
    if args.resume:
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint.get("best_acc", 0.0)

    # Training loop
    print(f"Starting training for {config.epochs} epochs...")
    for epoch in range(start_epoch, config.epochs):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, config, epoch,
            step_offset=epoch * len(train_loader)
        )

        # Evaluate
        if (epoch + 1) % config.eval_interval == 0:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, config)
            print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            if config.use_wandb:
                import wandb
                wandb.log({"val/loss": val_loss, "val/acc": val_acc, "epoch": epoch})

            # Checkpoint
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "best_acc": best_acc,
                    "config": vars(config),
                }, ckpt_dir / "best.pt")
                print(f"  ✅ New best: {best_acc:.2f}%")

        # Save periodic
        if (epoch + 1) % config.save_interval == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "best_acc": best_acc,
                "config": vars(config),
            }, ckpt_dir / f"epoch_{epoch}.pt")

        if scheduler:
            scheduler.step()

    print(f"Training complete. Best val acc: {best_acc:.2f}%")

    # Final test evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion, device, config)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    if config.use_wandb:
        import wandb
        wandb.log({"test/loss": test_loss, "test/acc": test_acc})
        wandb.finish()


if __name__ == "__main__":
    main()