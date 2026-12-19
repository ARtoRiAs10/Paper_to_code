#!/usr/bin/env python3
"""
Basic usage examples for Transformer.

Run: python examples/basic_usage.py
"""

import torch
from config import get_config
from model import Transformer, build_model


def example_1_basic_forward():
    """Basic forward pass."""
    print("=" * 60)
    print("Example 1: Basic Forward Pass")
    print("=" * 60)
    
    config = get_config("smoke")
    model = build_model(config)
    
    batch_size = 2
    seq_len = 16
    
    # Random token sequences
    src = torch.randint(1, config.src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(1, config.tgt_vocab_size, (batch_size, seq_len))
    
    # Forward pass
    logits = model(src, tgt)
    
    print(f"Source shape: {src.shape}")
    print(f"Target shape: {tgt.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Model params: {model.get_num_params():,}")
    print()


def example_2_encode_decode():
    """Separate encode/decode (for inference)."""
    print("=" * 60)
    print("Example 2: Encode/Decode Separately")
    print("=" * 60)
    
    config = get_config("smoke")
    model = build_model(config)
    model.eval()
    
    batch_size = 1
    seq_len = 16
    
    src = torch.randint(1, config.src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(1, config.tgt_vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        # Encode once
        enc_output = model.encode(src)
        print(f"Encoder output shape: {enc_output.shape}")
        
        # Decode multiple times with same encoder output
        for i in range(3):
            dec_output = model.decode(tgt, enc_output)
            logits = model.fc_out(dec_output)
            print(f"  Decode {i+1}: logits shape = {logits.shape}")
    print()


def example_3_masks():
    """Mask generation."""
    print("=" * 60)
    print("Example 3: Mask Generation")
    print("=" * 60)
    
    config = get_config("smoke")
    model = build_model(config)
    
    batch_size = 2
    seq_len = 10
    
    # Source with padding (0 = pad token)
    src = torch.randint(1, config.src_vocab_size, (batch_size, seq_len))
    src[0, -3:] = 0  # Pad last 3 positions of first sequence
    
    src_mask = model.make_src_mask(src)
    print(f"Source mask shape: {src_mask.shape}")
    print(f"Source mask (first seq): {src_mask[0, 0, 0].tolist()}")
    print(f"  (False = masked/padded)")
    
    # Target with causal mask
    tgt = torch.randint(1, config.tgt_vocab_size, (batch_size, seq_len))
    tgt_mask = model.make_tgt_mask(tgt)
    print(f"\nTarget mask shape: {tgt_mask.shape}")
    print(f"Target mask (first seq, first 5x5):")
    print(tgt_mask[0, 0, :5, :5].int())
    print()


def example_4_greedy_generation():
    """Greedy decoding."""
    print("=" * 60)
    print("Example 4: Greedy Generation")
    print("=" * 60)
    
    config = get_config("smoke")
    model = build_model(config)
    model.eval()
    
    # Source sequence
    src = torch.randint(1, config.src_vocab_size, (1, 16))
    src_mask = model.make_src_mask(src)
    
    # Greedy decode
    max_len = 20
    start_symbol = 1  # BOS
    end_symbol = 2    # EOS
    
    with torch.no_grad():
        enc_output = model.encode(src, src_mask)
        tgt = torch.tensor([[start_symbol]])
        
        for step in range(max_len):
            tgt_mask = model.make_tgt_mask(tgt)
            dec_output = model.decode(tgt, enc_output, src_mask, tgt_mask)
            logits = model.fc_out(dec_output)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            
            if next_token.item() == end_symbol:
                print(f"  Stopped at step {step+1} (EOS)")
                break
    
    print(f"Generated sequence length: {tgt.shape[1]}")
    print(f"Generated tokens: {tgt[0].tolist()}")
    print()


def example_5_training_step():
    """Single training step."""
    print("=" * 60)
    print("Example 5: Single Training Step")
    print("=" * 60)
    
    config = get_config("smoke")
    model = build_model(config)
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    
    batch_size = 4
    seq_len = 32
    
    src = torch.randint(1, config.src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(1, config.tgt_vocab_size, (batch_size, seq_len))
    
    # Teacher forcing: shift target
    tgt_input = tgt[:, :-1]
    tgt_target = tgt[:, 1:]
    
    # Forward
    logits = model(src, tgt_input)
    loss = criterion(logits.view(-1, logits.size(-1)), tgt_target.view(-1))
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Gradients computed: {all(p.grad is not None for p in model.parameters())}")
    print()


def example_6_model_variants():
    """Different model sizes."""
    print("=" * 60)
    print("Example 6: Model Variants")
    print("=" * 60)
    
    from model import Transformer_Base, Transformer_Big
    
    for name, fn in [("Base", Transformer_Base), ("Big", Transformer_Big)]:
        config = get_config("smoke")
        model = fn(config)
        print(f"{name}: {model.get_num_params():,} params")
    print()


if __name__ == "__main__":
    example_1_basic_forward()
    example_2_encode_decode()
    example_3_masks()
    example_4_greedy_generation()
    example_5_training_step()
    example_6_model_variants()
    print("All examples completed successfully!")