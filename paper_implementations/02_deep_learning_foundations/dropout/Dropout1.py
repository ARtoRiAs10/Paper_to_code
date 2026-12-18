######### Pytorch Implementation

import torch
import torch.nn as nn

# Create a dropout layer with dropout rate 0.5
dropout_layer = nn.Dropout(p=0.5)

# Input data (batch of 4 samples, each with 3 features)
X = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0],
                  [7.0, 8.0, 9.0],
                  [10.0, 11.0, 12.0]])

# Forward pass during training
output_train = dropout_layer(X)
print("Output during training:\n", output_train)

# Forward pass during inference
dropout_layer.eval()  # Set the model to evaluation mode
output_test = dropout_layer(X)
print("Output during inference:\n", output_test)