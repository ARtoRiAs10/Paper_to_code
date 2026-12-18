#!/usr/bin/env python3
"""
Training script for VGG.

Usage:
    python train.py --config smoke
    python train.py --config cifar10
    python train.py --config paper --wandb
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import VGG, build_model


# ============================================================
# Data Augmentation & Loading
# ============================================================

def get_cifar10_transforms(train: bool = True):
    """Standard CIFAR-10 transforms."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])


def get_cifar100_transforms(train: bool = True):
    """Standard CIFAR-100 transforms."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])


def get_imagenet_transforms(train: bool = True):
    """Standard ImageNet transforms (224x224)."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def get_dataloaders(config: Config):
    """Return (train_loader, val_loader, test_loader) based on config.dataset."""
    dataset_name = config.dataset.lower()

    if dataset_name == "cifar10":
        train_transform = get_cifar10_transforms(train=True)
        test_transform = get_cifar10_transforms(train=False)

        train_dataset = torchvision.datasets.CIFAR10(
            root=config.data_dir, train=True, download=True, transform=train_transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=config.data_dir, train=False, download=True, transform=test_transform
        )

        # Split test into val/test (5000 each) for validation during training
        val_size = 5000
        test_size = len(test_dataset) - val_size
        val_dataset, test_dataset = torch.utils.data.random_split(
            test_dataset, [val_size, test_size],
            generator=torch.Generator().manual_seed(config.seed)
        )

    elif dataset_name == "cifar100":
        train_transform = get_cifar100_transforms(train=True)
        test_transform = get_cifar100_transforms(train=False)

        train_dataset = torchvision.datasets.CIFAR100(
            root=config.data_dir, train=True, download=True, transform=train_transform
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=config.data_dir, train=False, download=True, transform=test_transform
        )

        val_size = 5000
        test_size = len(test_dataset) - val_size
        val_dataset, test_dataset = torch.utils.data.random_split(
            test_dataset, [val_size, test_size],
            generator=torch.Generator().manual_seed(config.seed)
        )

    elif dataset_name == "imagenet":
        train_transform = get_imagenet_transforms(train=True)
        test_transform = get_imagenet_transforms(train=False)

        train_dir = Path(config.data_dir) / "train"
        val_dir = Path(config.data_dir) / "val"

        if not train_dir.exists():
            raise FileNotFoundError(f"ImageNet train directory not found: {train_dir}")

        train_dataset = torchvision.datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = torchvision.datasets.ImageFolder(val_dir, transform=test_transform)
        test_dataset = val_dataset  # Use val as test for ImageNet

    elif dataset_name == "synthetic":
        # For quick smoke tests without downloading data
        from torch.utils.data import TensorDataset
        train_dataset = TensorDataset(
            torch.randn(1000, 3, 32, 32),
            torch.randint(0, 10, (1000,))
        )
        val_dataset = TensorDataset(
            torch.randn(500, 3, 32, 32),
            torch.randint(0, 10, (500,))
        )
        test_dataset = TensorDataset(
            torch.randn(500, 3, 32, 32),
            torch.randint(0, 10, (500,))
        )

    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    print(f"Dataset: {dataset_name}")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader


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
    parser = argparse.ArgumentParser(description="Train VGG")
    parser.add_argument("--config", default="smoke", choices=list(__import__("config").CONFIGS.keys()),
                        help="Config name (smoke, dev, cifar10, cifar100, paper, vgg11, vgg19)")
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
    print(f"Model: {model.__class__.__name__} (variant={config.model_kwargs.get('variant')})")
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
    elif config.scheduler == "multistep":
        # Paper: decay by 10 at epochs 30, 60, 90 (for 100 epochs)
        # For CIFAR (200 epochs): decay at 60, 120, 160
        if config.epochs <= 100:
            milestones = [30, 60, 90]
        else:
            milestones = [60, 120, 160]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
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
                wandb.log({"val/loss": val_loss, "val/acc": val_acc, "epoch": epoch, "lr": optimizer.param_groups[0]['lr']})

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