############## implementation using  python and numpy only


import numpy as np

class LeNet5:
    def __init__(self):
        # Initialize weights and biases for each layer
        self.conv1 = np.random.randn(6, 1, 5, 5) * 0.01  # 6 filters, 1 input channel, 5x5 kernel
        self.conv2 = np.random.randn(16, 6, 5, 5) * 0.01  # 16 filters, 6 input channels, 5x5 kernel
        self.fc1 = np.random.randn(120, 400) * 0.01  # Fully connected layer
        self.fc2 = np.random.randn(84, 120) * 0.01  # Fully connected layer
        self.fc3 = np.random.randn(10, 84) * 0.01  # Output layer (10 classes for MNIST)

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, x):
        # Conv1 -> ReLU -> AvgPool
        x = self.relu(np.convolve(x, self.conv1, mode='valid'))
        x = np.mean(x.reshape(6, 24, 24), axis=(1, 2))  # AvgPool (simplified)

        # Conv2 -> ReLU -> AvgPool
        x = self.relu(np.convolve(x, self.conv2, mode='valid'))
        x = np.mean(x.reshape(16, 8, 8), axis=(1, 2))  # AvgPool (simplified)

        # Flatten
        x = x.flatten()

        # Fully connected layers
        x = self.relu(np.dot(self.fc1, x))
        x = self.relu(np.dot(self.fc2, x))
        x = self.softmax(np.dot(self.fc3, x))

        return x

if __name__ == "__main__":
    # Example usage
    model = LeNet5()
    input_image = np.random.randn(1, 32, 32)  # Simulate a 32x32 grayscale image
    output = model.forward(input_image)
    print("Output probabilities:", output)
