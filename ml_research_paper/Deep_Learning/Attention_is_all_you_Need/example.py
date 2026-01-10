# Example parameters
src_vocab_size = 1000
tgt_vocab_size = 1000
d_model = 512
batch_size = 32
max_seq_len = 100

# Initialize model
model = Transformer(src_vocab_size, tgt_vocab_size, d_model)

# Dummy input
src = torch.randint(0, src_vocab_size, (batch_size, max_seq_len))
tgt = torch.randint(0, tgt_vocab_size, (batch_size, max_seq_len))

# Forward pass
output = model(src, tgt)
print(output.shape)  # (32, 100, 1000)