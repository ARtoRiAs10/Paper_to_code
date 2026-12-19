#!/usr/bin/env python3
"""
Evaluation script for Transformer.

Usage:
    python eval.py --checkpoint checkpoints/best.pt --config paper
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import Transformer, build_model, transformer_loss


def get_dataloaders(config: Config):
    """Return test dataloader (synthetic for now)."""
    from torch.utils.data import TensorDataset, DataLoader

    seq_len = config.max_seq_len
    test_size = 200

    test_src = torch.randint(1, config.src_vocab_size, (test_size, seq_len))
    test_tgt = torch.randint(1, config.tgt_vocab_size, (test_size, seq_len))
    test_tgt[:, 1:] = test_src[:, :-1].clone()
    test_tgt[:, 0] = 1

    test_data = TensorDataset(test_src, test_tgt)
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
    total_tokens = 0
    total_correct = 0
    total_targets = 0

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

        # Accuracy (excluding padding)
        preds = logits.argmax(dim=-1)
        mask = tgt_target != 0
        total_correct += (preds[mask] == tgt_target[mask]).sum().item()
        total_targets += mask.sum().item()

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    ppl = torch.exp(torch.tensor(avg_loss)).item() if avg_loss < 20 else float('inf')
    acc = 100.0 * total_correct / total_targets if total_targets > 0 else 0

    return avg_loss, ppl, acc


def main():
    parser = argparse.ArgumentParser(description="Evaluate Transformer")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--config", default="paper", choices=list(__import__("config").CONFIGS.keys()))
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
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
    model.eval()
    print("Model loaded and ready")

    # Data
    test_loader = get_dataloaders(config)

    # Loss
    criterion = lambda logits, targets: transformer_loss(
        logits, targets, pad_idx=0, label_smoothing=0.0  # No label smoothing for eval
    )

    # Evaluate
    print("Evaluating...")
    test_loss, test_ppl, test_acc = evaluate(model, test_loader, criterion, device, config)

    print(f"\nResults:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test PPL:  {test_ppl:.2f}")
    print(f"  Test Acc:  {test_acc:.2f}%")


if __name__ == "__main__":
    main()