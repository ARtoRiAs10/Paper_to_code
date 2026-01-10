import numpy as np

class Dropout:
    def __init__(self, dropout_rate=0.5):
        """
        Initialize dropout layer.
        
        Args:
            dropout_rate (float): Probability of dropping a neuron (default: 0.5).
        """
        self.dropout_rate = dropout_rate
        self.mask = None

    def forward(self, X, training=True):
        """
        Forward pass for dropout.
        
        Args:
            X (numpy.ndarray): Input data.
            training (bool): Whether the model is in training mode (default: True).
        
        Returns:
            numpy.ndarray: Output after applying dropout.
        """
        if training:
            # Generate a binary mask with probability (1 - dropout_rate)
            self.mask = np.random.binomial(1, 1 - self.dropout_rate, size=X.shape) / (1 - self.dropout_rate)
            return X * self.mask
        else:
            # During inference, no dropout is applied
            return X

    def backward(self, dX):
        """
        Backward pass for dropout.
        
        Args:
            dX (numpy.ndarray): Gradient of the loss with respect to the output.
        
        Returns:
            numpy.ndarray: Gradient of the loss with respect to the input.
        """
        return dX * self.mask

# Example usage
if __name__ == "__main__":
    # Create a dropout layer with dropout rate 0.5
    dropout_layer = Dropout(dropout_rate=0.5)

    # Input data (batch of 4 samples, each with 3 features)
    X = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9],
                  [10, 11, 12]])

    # Forward pass during training
    output_train = dropout_layer.forward(X, training=True)
    print("Output during training:\n", output_train)

    # Forward pass during inference
    output_test = dropout_layer.forward(X, training=False)
    print("Output during inference:\n", output_test)