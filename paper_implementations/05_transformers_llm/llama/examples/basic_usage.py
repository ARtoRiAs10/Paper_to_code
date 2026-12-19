"""
Basic usage example for LLaMA model.
"""
import torch
from llama import LLaMA, LLaMAConfig, LLAMA_CONFIGS


def main():
    print("=" * 60)
    print("LLaMA Basic Usage Example")
    print("=" * 60)
    
    # 1. Create from preset (7B, 13B, 33B, 65B)
    print("\n1. Creating model from preset...")
    model = LLaMA.from_pretrained_name("7B")
    print(f"Model: LLaMA-7B")
    print(f"Params: {model.get_num_params():,} (non-embedding)")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
    
    # 2. Custom small config for testing
    print("\n2. Creating custom small model for testing...")
    config = LLaMAConfig(
        dim=256,
        n_layers=4,
        n_heads=8,
        vocab_size=32000,
        max_seq_len=512
    )
    small_model = LLaMA(config)
    print(f"Small model params: {small_model.get_num_params():,}")
    
    # 3. Forward pass
    print("\n3. Forward pass...")
    batch_size, seq_len = 2, 128
    tokens = torch.randint(0, 32000, (batch_size, seq_len))
    
    # Training mode (with targets)
    small_model.train()
    logits, loss = small_model(tokens, targets=tokens)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Inference mode (no targets)
    small_model.eval()
    with torch.no_grad():
        logits, _ = small_model(tokens)
    print(f"Inference logits shape: {logits.shape}")
    
    # 4. Text generation
    print("\n4. Text generation...")
    prompt = torch.tensor([[1, 450, 3210, 298, 2600]])  # Dummy token IDs
    print(f"Prompt length: {prompt.shape[1]}")
    
    generated = small_model.generate(
        prompt,
        max_new_tokens=20,
        temperature=0.8,
        top_k=50,
        top_p=0.9
    )
    print(f"Generated length: {generated.shape[1]}")
    print(f"Generated tokens: {generated[0].tolist()}")
    
    # 5. Different generation strategies
    print("\n5. Generation strategies...")
    
    # Greedy (temperature=0)
    greedy = small_model.generate(prompt, max_new_tokens=10, temperature=0.0)
    print(f"Greedy: {greedy[0].tolist()}")
    
    # Sampling with temperature
    sampled = small_model.generate(prompt, max_new_tokens=10, temperature=0.7)
    print(f"Sampled (temp=0.7): {sampled[0].tolist()}")
    
    # Top-p sampling
    top_p = small_model.generate(prompt, max_new_tokens=10, temperature=1.0, top_p=0.9)
    print(f"Top-p (p=0.9): {top_p[0].tolist()}")
    
    # 6. Model info
    print("\n6. Model configuration:")
    print(f"  dim: {config.dim}")
    print(f"  n_layers: {config.n_layers}")
    print(f"  n_heads: {config.n_heads}")
    print(f"  n_kv_heads: {config.n_kv_heads or config.n_heads}")
    print(f"  vocab_size: {config.vocab_size}")
    print(f"  max_seq_len: {config.max_seq_len}")
    print(f"  ffn_hidden_dim: {config.ffn_hidden_dim}")
    print(f"  head_dim: {config.head_dim}")
    print(f"  rope_theta: {config.rope_theta}")
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()