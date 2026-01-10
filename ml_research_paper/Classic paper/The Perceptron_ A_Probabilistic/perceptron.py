import numpy as np

class Perceptron:
    """
    Rosenblatt's Perceptron implementation for binary classification
    
    Parameters:
    - learning_rate: float (default=0.01)
    - n_epochs: int (default=100)
    - random_state: int (default=42)
    """
    
    def __init__(self, learning_rate=0.01, n_epochs=100, random_state=42):
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.weights = None
        self.bias = None
        self.losses = []
        
    def initialize_parameters(self, n_features):
        """Initialize weights and bias"""
        rgen = np.random.RandomState(self.random_state)
        self.weights = rgen.normal(loc=0.0, scale=0.01, size=n_features)
        self.bias = np.zeros(1)
        
    def activation(self, x):
        """Step activation function"""
        return np.where(x >= 0.0, 1, 0)
    
    def fit(self, X, y):
        """
        Train the perceptron
        
        Parameters:
        - X: Feature matrix (n_samples, n_features)
        - y: Target vector (n_samples,)
        """
        n_samples, n_features = X.shape
        self.initialize_parameters(n_features)
        
        for epoch in range(self.n_epochs):
            errors = 0
            for idx, (x_i, y_i) in enumerate(zip(X, y)):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_pred = self.activation(linear_output)
                
                update = self.lr * (y_i - y_pred)
                self.weights += update * x_i
                self.bias += update
                
                errors += int(update != 0.0)
            
            self.losses.append(errors / n_samples)
            
    def predict(self, X):
        """Make predictions"""
        linear_output = np.dot(X, self.weights) + self.bias
        return self.activation(linear_output)