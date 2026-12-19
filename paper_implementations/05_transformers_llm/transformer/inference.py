#!/usr/bin/env python3
"""
Inference / demo script for Transformer.

Usage:
    python inference.py --checkpoint checkpoints/best.pt --config paper --src "input sequence"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, Config
from model import Transformer, build_model


def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int = 1,
    end_symbol: int = 2
) -> torch.Tensor:
    """
    Greedy decoding for inference.
    
    Args:
        model: Transformer model
        src: (1, src_len) source sequence
        src_mask: source mask
        max_len: maximum generation length
        start_symbol: BOS token id
        end_symbol: EOS token id
    Returns:
        Generated sequence (1, gen_len)
    """
    model.eval()
    device = src.device
    
    # Encode source
    with torch.no_grad():
        enc_output = model.encode(src, src_mask)
    
    # Initialize target with start symbol
    tgt = torch.tensor([[start_symbol]], device=device, dtype=torch.long)
    
    for _ in range(max_len - 1):
        tgt_mask = model.make_tgt_mask(tgt)
        with torch.no_grad():
            dec_output = model.decode(tgt, enc_output, src_mask, tgt_mask)
            logits = model.fc_out(dec_output)
            # Get next token
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        
        tgt = torch.cat([tgt, next_token], dim=1)
        
        # Stop if EOS
        if next_token.item() == end_symbol:
            break
    
    return tgt


def beam_search_decode(
    model: Transformer,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    beam_size: int = 4,
    start_symbol: int = 1,
    end_symbol: int = 2
) -> torch.Tensor:
    """
    Beam search decoding for inference.
    """
    model.eval()
    device = src.device
    
    with torch.no_grad():
        enc_output = model.encode(src, src_mask)
    
    # Beam: list of (sequence, score)
    beams = [(torch.tensor([[start_symbol]], device=device), 0.0)]
    completed = []
    
    for _ in range(max_len - 1):
        new_beams = []
        for seq, score in beams:
            if seq[0, -1].item() == end_symbol:
                completed.append((seq, score))
                continue
            
            tgt_mask = model.make_tgt_mask(seq)
            dec_output = model.decode(seq, enc_output, src_mask, tgt_mask)
            logits = model.fc_out(dec_output)
            log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)
            
            topk_log_probs, topk_indices = log_probs.topk(beam_size, dim=-1)
            
            for i in range(beam_size):
                next_token = topk_indices[:, i:i+1]
                new_seq = torch.cat([seq, next_token], dim=1)
                new_score = score + topk_log_probs[:, i].item()
                new_beams.append((new_seq, new_score))
        
        # Keep top beam_size
        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]
        
        # Check if all beams finished
        if all(b[0][0, -1].item() == end_symbol for b in beams):
            completed.extend(beams)
            break
    
    # Add remaining beams to completed
    completed.extend(beams)
    
    # Return best completed sequence
    best_seq = max(completed, key=lambda x: x[1])[0]
    return best_seq


def preprocess_input(input_data, config: Config, vocab=None):
    """
    Convert raw input to model tensor.
    REPLACE with actual tokenization (e.g., SentencePiece, BPE, etc.)
    """
    # For demo: simple character-level or word-level tokenization
    if isinstance(input_data, str):
        # Simple space-separated tokenization
        tokens = input_data.split()
        # Map to vocab indices (dummy mapping for demo)
        if vocab is None:
            # Use simple hash-based mapping
            token_ids = [hash(t) % (config.src_vocab_size - 2) + 2 for t in tokens]  # 0=pad, 1=bos, 2=unk
        else:
            token_ids = [vocab.get(t, 2) for t in tokens]
    elif isinstance(input_data, list):
        token_ids = input_data
    else:
        token_ids = [1]  # default BOS
    
    # Add BOS/EOS and truncate
    max_len = config.max_seq_len - 2
    token_ids = [1] + token_ids[:max_len] + [2]  # BOS + tokens + EOS
    
    return torch.tensor([token_ids], dtype=torch.long)


def postprocess_output(output: torch.Tensor, vocab=None):
    """
    Convert model output to human-readable format.
    """
    # Remove BOS/EOS
    tokens = output[0].tolist()
    if tokens[0] == 1:
        tokens = tokens[1:]
    if 2 in tokens:
        tokens = tokens[:tokens.index(2)]
    
    if vocab is None:
        return tokens
    
    # Decode using vocab
    inv_vocab = {v: k for k, v in vocab.items()}
    return " ".join(inv_vocab.get(t, "<unk>") for t in tokens)


def main():
    parser = argparse.ArgumentParser(description="Run inference with Transformer")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--config", default="paper", choices=list(__import__("config").CONFIGS.keys()))
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda)")
    parser.add_argument("--src", type=str, default=None, help="Source sequence (space-separated tokens)")
    parser.add_argument("--beam", type=int, default=1, help="Beam size (1 = greedy)")
    parser.add_argument("--max_len", type=int, default=100, help="Maximum generation length")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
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

    if args.interactive:
        print("\nInteractive mode (Ctrl+C to exit)")
        while True:
            try:
                user_input = input("\nEnter source sequence: ").strip()
                if not user_input:
                    continue
                
                src = preprocess_input(user_input, config).to(device)
                src_mask = model.make_src_mask(src)
                
                if args.beam > 1:
                    output = beam_search_decode(model, src, src_mask, args.max_len, args.beam)
                else:
                    output = greedy_decode(model, src, src_mask, args.max_len)
                
                result = postprocess_output(output)
                print(f"Generated: {result}")
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except EOFError:
                break
    elif args.src:
        src = preprocess_input(args.src, config).to(device)
        src_mask = model.make_src_mask(src)
        
        if args.beam > 1:
            output = beam_search_decode(model, src, src_mask, args.max_len, args.beam)
        else:
            output = greedy_decode(model, src, src_mask, args.max_len)
        
        result = postprocess_output(output)
        print(f"Source: {args.src}")
        print(f"Generated: {result}")
    else:
        print("Provide --src or use --interactive")


if __name__ == "__main__":
    main()