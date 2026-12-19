"""
Basic usage example for LLaMA 2 model with Grouped-Query Attention.
"""
import torch
from llama2 import LLaMA2, LLaMA2Config, LLAMA2_CONFIGS, format_llama2_chat


def main():
    print("=" * 60)
    print("LLaMA 2 Basic Usage Example")
    print("=" * 60)
    
    # 1. Create from preset (7B, 13B, 70B)
    print("\n1. Creating model from preset...")
    model = LLaMA2.from_pretrained_name("7B")
    print(f"Model: LLaMA-2-7B")
    print(f"Params: {model.get_num_params():,} (non-embedding)")
    print(f"Context length: {model.config.max_seq_len}")
    print(f"GQA: {model.config.n_heads} heads, {model.config.n_kv_heads} KV heads")
    print(f"Repetition factor: {model.config.n_heads // model.config.n_kv_heads}x")
    
    # 2. Custom small config for testing
    print("\n2. Creating custom small model for testing...")
    config = LLaMA2Config(
        dim=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,  # GQA: 4x repetition
        vocab_size=32000,
        max_seq_len=512
    )
    small_model = LLaMA2(config)
    print(f"Small model params: {small_model.get_num_params():,}")
    print(f"GQA: {config.n_heads} heads, {config.n_kv_heads} KV heads")
    
    # 3. Forward pass
    print("\n3. Forward pass...")
    batch_size, seq_len = 2, 128
    tokens = torch.randint(0, 32000, (batch_size, seq_len))
    
    small_model.train()
    logits, loss = small_model(tokens, targets=tokens)
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    small_model.eval()
    with torch.no_grad():
        logits, _ = small_model(tokens)
    print(f"Inference logits shape: {logits.shape}")
    
    # 4. Text generation
    print("\n4. Text generation...")
    prompt = torch.tensor([[1, 450, 3210, 298, 2600]])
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
    
    # 5. Compare all presets
    print("\n5. LLaMA 2 Model Family:")
    print(f"{'Model':<6} {'Params':>12} {'Layers':>6} {'Heads':>6} {'KV Heads':>8} {'GQA Factor':>10}")
    print("-" * 60)
    for name in ["7B", "13B", "70B"]:
        m = LLaMA2.from_pretrained_name(name)
        factor = m.config.n_heads // m.config.n_kv_heads
        print(f"{name:<6} {m.get_num_params():>12,} {m.config.n_layers:>6} "
              f"{m.config.n_heads:>6} {m.config.n_kv_heads:>8} {factor:>10}x")
    
    # 6. Chat template
    print("\n6. LLaMA-2-Chat Template:")
    system = "You are a helpful, respectful and honest assistant."
    user = "What is the capital of France?"
    formatted = format_llama2_chat(system, user)
    print(formatted)
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()