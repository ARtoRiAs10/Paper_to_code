#!/usr/bin/env python3
"""
Evaluation script for {{SLUG}}.

Usage:
    python eval.py --checkpoint checkpoints/best.pt --config paper
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import {{MODEL_CLASS}, build_model


def get_dataloaders(config: Config):
    """Return (train_loader, val_loader, test_loader)."""
    # ---- REPLACE with actual dataset ----
    from torch.utils.data import TensorDataset

    test_data = TensorDataset(
        torch.randn(500, 10),
        torch.randint(0, 10, (500,))
    )

    test_loader = DataLoader(
        test_data,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return test_loader


@torch.no_grad()
def evaluate(model, loader, criterion, device, config):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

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

        all_preds.append(predicted.cpu())
        all_targets.append(targets.cpu())

    avg_loss = total_loss / total
    acc = 100.0 * correct / total

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    return avg_loss, acc, all_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description=f"Evaluate {{MODEL_CLASS}}")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--config", default="paper", choices=list(__import__("config").CONFIGS.keys()))
    parser.add_argument("--device", default=None, help="Override device")
    parser.add_argument("--output", type=str, default=None, help="Save predictions to file")
    args = parser.parse_args()

    config = get_config(args.config)
    if args.device:
        config.device = args.device

    device = torch.device(config.device)
    print(f"Using device: {device}")

    # Model
    model = build_model(config).to(device)
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    print(f"Model loaded (epoch {checkpoint.get('epoch', '?')})")

    # Data
    test_loader = get_dataloaders(config)

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Evaluate
    test_loss, test_acc, preds, targets = evaluate(model, test_loader, criterion, device, config)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")

    # Per-class accuracy (if classification)
    num_classes = config.model_kwargs.get("num_classes", 10)
    if num_classes <= 100:
        from collections import Counter
        correct_per_class = Counter()
        total_per_class = Counter()
        for p, t in zip(preds, targets):
            total_per_class[t.item()] += 1
            if p == t:
                correct_per_class[t.item()] += 1
        print("\nPer-class accuracy:")
        for c in range(num_classes):
            if total_per_class[c] > 0:
                acc = 100.0 * correct_per_class[c] / total_per_class[c]
                print(f"  Class {c}: {acc:.2f}% ({correct_per_class[c]}/{total_per_class[c]})")

    # Save predictions
    if args.output:
        import json
        out = {
            "predictions": preds.tolist(),
            "targets": targets.tolist(),
            "accuracy": test_acc,
            "loss": test_loss,
        }
        with open(args.output, "w") as f:
            json.dump(out, f)
        print(f"\nPredictions saved to {args.output}")


if __name__ == "__main__":
    main()