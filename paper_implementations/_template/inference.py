#!/usr/bin/env python3
"""
Inference / demo script for {{SLUG}}.

Usage:
    python inference.py --checkpoint checkpoints/best.pt --input "example input"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import {{MODEL_CLASS}, build_model


def preprocess_input(input_data, config: Config):
    """Convert raw input to model tensor. REPLACE with actual preprocessing."""
    # Example: tokenize text, resize image, normalize, etc.
    # For now, return random tensor
    return torch.randn(1, 10)


def postprocess_output(output: torch.Tensor, config: Config):
    """Convert model output to human-readable format. REPLACE."""
    # Example: argmax, decode tokens, etc.
    return output.argmax(dim=-1).item()


def main():
    parser = argparse.ArgumentParser(description=f"Run inference with {{MODEL_CLASS}}")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--config", default="paper", choices=list(__import__("config").CONFIGS.keys()))
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
    parser.add_argument("--input", type=str, default=None, help="Input data (path or string)")
    parser.add_argument("--batch", action="store_true", help="Process batch from file")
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

    # Input handling
    if args.batch:
        # TODO: implement batch processing from file
        print("Batch mode not implemented yet")
        return

    if args.input is None:
        # Interactive mode
        print("\nInteractive mode (Ctrl+C to exit)")
        while True:
            try:
                user_input = input("\nEnter input: ").strip()
                if not user_input:
                    continue
                x = preprocess_input(user_input, config).to(device)
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
                        output = model(x)
                result = postprocess_output(output, config)
                print(f"Output: {result}")
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except EOFError:
                break
    else:
        # Single inference
        x = preprocess_input(args.input, config).to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
                output = model(x)
        result = postprocess_output(output, config)
        print(f"Input: {args.input}")
        print(f"Output: {result}")


if __name__ == "__main__":
    main()