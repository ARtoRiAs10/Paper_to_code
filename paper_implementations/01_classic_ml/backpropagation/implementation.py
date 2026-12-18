import numpy as np

# Activation functions and derivatives
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(y):
    return y * (1 - y)

# Loss functions and derivatives
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_derivative(y_true, y_pred):
    return 2 * (y_pred - y_true) / y_true.size

# Neural network components
class Layer:
    def __init__(self, input_size, output_size, activation, activation_deriv):
        self.weights = np.random.randn(input_size, output_size) * 0.1
        self.bias = np.zeros(output_size)
        self.activation = activation
        self.activation_deriv = activation_deriv
        self.last_input = None
        self.last_activation = None

    def forward(self, x):
        self.last_input = x
        z = np.dot(x, self.weights) + self.bias
        self.last_activation = self.activation(z)
        return self.last_activation

    def backward(self, grad_output, learning_rate):
        delta = grad_output * self.activation_deriv(self.last_activation)
        grad_weights = np.dot(self.last_input.T, delta)
        grad_bias = np.sum(delta, axis=0)
        grad_input = np.dot(delta, self.weights.T)
        
        # Update parameters
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias
        
        return grad_input

class NeuralNetwork:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad, learning_rate):
        for layer in reversed(self.layers):
            grad = layer.backward(grad, learning_rate)

    def train(self, X, y, learning_rate, epochs):
        for epoch in range(epochs):
            total_loss = 0
            for x_i, y_i in zip(X, y):
                x_i = x_i.reshape(1, -1)
                y_i = y_i.reshape(1, -1)
                
                # Forward pass
                output = self.forward(x_i)
                loss = mse_loss(y_i, output)
                total_loss += loss
                
                # Backward pass
                grad = mse_derivative(y_i, output)
                self.backward(grad, learning_rate)
            
            # Log training progress
            if epoch % 1000 == 0:
                avg_loss = total_loss / len(X)
                print(f"Epoch {epoch}, Loss: {avg_loss:.6f}")

# Example: XOR problem
if __name__ == "__main__":
    # Dataset
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # Network architecture (input: 2, hidden: 2, output: 1)
    nn = NeuralNetwork([
        Layer(2, 2, sigmoid, sigmoid_derivative),
        Layer(2, 1, sigmoid, sigmoid_derivative)
    ])

    # Train the network
    nn.train(X, y, learning_rate=0.1, epochs=10000)

    # Test the network
    print("\nTest Results:")
    for x in X:
        prediction = nn.forward(x.reshape(1, -1))
        print(f"Input: {x} -> Output: {prediction[0][0]:.4f}")