import torch
import torch.nn as nn

class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, hidden_states, attention_mask=None):
        batch_size = hidden_states.size(0)
        
        Q = self.query(hidden_states).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        K = self.key(hidden_states).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        V = self.value(hidden_states).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        
        scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(torch.tensor(self.head_dim))
        if attention_mask is not None:
            scores += attention_mask
            
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(self.dropout(attn_weights), V)
        
        attn_output = attn_output.transpose(1,2).contiguous().view(batch_size, -1, self.num_heads*self.head_dim)
        return attn_output