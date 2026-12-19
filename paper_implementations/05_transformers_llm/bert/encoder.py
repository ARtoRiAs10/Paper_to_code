import torch
import torch.nn as nn

from attention import BertSelfAttention

class BertEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attention = BertSelfAttention(config)
        self.attention_output = nn.Linear(config.hidden_size, config.hidden_size)
        self.intermediate = nn.Linear(config.hidden_size, config.intermediate_size)
        self.output = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.activation = nn.GELU()

    def forward(self, hidden_states, attention_mask=None):
        # Self-attention
        attn_output = self.self_attention(hidden_states, attention_mask)
        attn_output = self.attention_output(attn_output)
        attn_output = self.dropout(attn_output)
        hidden_states = self.LayerNorm(hidden_states + attn_output)
        
        # Feed-forward
        intermediate = self.activation(self.intermediate(hidden_states))
        layer_output = self.output(intermediate)
        layer_output = self.dropout(layer_output)
        return self.LayerNorm(hidden_states + layer_output)