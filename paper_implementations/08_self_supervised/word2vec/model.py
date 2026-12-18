import torch
import torch.nn as nn
import torch.nn.functional as F

class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.input_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.output_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.init_embeddings(embedding_dim)
    
    def init_embeddings(self, embedding_dim):
        self.input_embeddings.weight.data.uniform_(-0.5/embedding_dim, 0.5/embedding_dim)
        self.output_embeddings.weight.data.uniform_(-0.5/embedding_dim, 0.5/embedding_dim)
    
    def forward(self, center, context, negs):
        # Positive pairs
        v = self.input_embeddings(center)     # (B, dim)
        u = self.output_embeddings(context)   # (B, dim)
        
        # Negative pairs
        neg_u = self.output_embeddings(negs)  # (B, K, dim)
        
        # Loss calculation
        pos_score = torch.sum(v * u, dim=1)   # (B,)
        pos_loss = F.logsigmoid(pos_score)
        
        neg_score = torch.bmm(neg_u, v.unsqueeze(2)).squeeze()  # (B, K)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
        
        return -(pos_loss + neg_loss).mean()