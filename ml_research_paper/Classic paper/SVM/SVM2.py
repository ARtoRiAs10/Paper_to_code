import numpy as np

class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        """
        Initialize the SVM model.
        :param learning_rate: Learning rate for gradient descent.
        :param lambda_param: Regularization parameter (C).
        :param n_iters: Number of iterations for training.
        """
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        """
        Train the SVM model using gradient descent.
        :param X: Training data (n_samples, n_features).
        :param y: Target labels (n_samples,).
        """
        n_samples, n_features = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent optimization
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (np.dot(x_i, self.weights) - self.bias) >= 1
                if condition:
                    self.weights -= self.lr * (2 * self.lambda_param * self.weights)
                else:
                    self.weights -= self.lr * (2 * self.lambda_param * self.weights - np.dot(x_i, y[idx]))
                    self.bias -= self.lr * y[idx]

    def predict(self, X):
        """
        Predict class labels for samples in X.
        :param X: Test data (n_samples, n_features).
        :return: Predicted labels (n_samples,).
        """
        linear_output = np.dot(X, self.weights) - self.bias
        return np.sign(linear_output)

# Example usage
if __name__ == "__main__":
    # Create a simple dataset
    X = np.array([[1, 2], [2, 3], [2, 1], [3, 2]])
    y = np.array([1, 1, -1, -1])

    # Initialize and train the SVM model
    svm = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
    svm.fit(X, y)

    # Make predictions
    predictions = svm.predict(X)
    print("Predictions:", predictions)