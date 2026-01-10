import torch
from torch.utils.data import DataLoader, TensorDataset

def train_model(model, training_pairs, neg_probs, num_epochs=5, batch_size=1024, lr=0.025):
    # Prepare data
    centers = torch.tensor([p[0] for p in training_pairs], dtype=torch.long)
    contexts = torch.tensor([p[1] for p in training_pairs], dtype=torch.long)
    dataset = TensorDataset(centers, contexts)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    neg_probs = torch.tensor(neg_probs, dtype=torch.float).to(device)
    
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in dataloader:
            centers_batch, contexts_batch = batch
            centers_batch = centers_batch.to(device)
            contexts_batch = contexts_batch.to(device)
            
            # Sample negatives
            K = 5
            batch_size = centers_batch.size(0)
            negs = torch.multinomial(neg_probs, batch_size * K, replacement=True)
            negs = negs.view(batch_size, K).to(device)
            
            # Compute loss
            loss = model(centers_batch, contexts_batch, negs)
            
            # Update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")
    
    return model