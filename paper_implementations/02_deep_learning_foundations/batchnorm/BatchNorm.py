import torch
import torch.nn as nn

# Define a model with BatchNorm
class ModelWithBN(nn.Module):
    def __init__(self):
        super(ModelWithBN, self).__init__()
        self.fc1 = nn.Linear(128, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x

# Example usage
model = ModelWithBN()
input_data = torch.randn(32, 128)  # Batch of 32 samples, each with 128 features
output = model(input_data)
print(output.shape)  # Output shape: (32, 10)