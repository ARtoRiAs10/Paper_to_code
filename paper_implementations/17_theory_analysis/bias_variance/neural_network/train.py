import numpy as np
from neural_network.neural_network import NeuralNetwork
from neural_network.utils import train_test_split, accuracy

# Generate synthetic data
np.random.seed(42)
X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, (1000, 1))

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the neural network
nn = NeuralNetwork(input_size=10, hidden_size=5, output_size=1, reg_lambda=0.01)
nn.train(X_train, y_train, epochs=10000, learning_rate=0.01)

# Predict and evaluate
y_pred = nn.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)
print(f"Accuracy: {accuracy(y_test, y_pred)}")