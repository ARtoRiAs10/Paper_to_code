import matplotlib.pyplot as plt
import numpy as np

def plot_decision_boundary(X, y, model, title="Perceptron Decision Boundary"):
    """
    Plot 2D decision boundary and data points
    
    Parameters:
    - X: Feature matrix (n_samples, 2)
    - y: Target vector (n_samples,)
    - model: Trained Perceptron model
    """
    plt.figure(figsize=(8, 6))
    
    # Plot data points
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], 
                color='blue', marker='o', label='Class 1')
    plt.scatter(X[y == -1][:, 0], X[y == -1][:, 1], 
                color='red', marker='x', label='Class -1')
    
    # Plot decision boundary
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)
    plt.legend()
    plt.show()

def plot_training_history(model):
    """Plot training error over epochs"""
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(model.losses)+1), model.losses, marker='o')
    plt.xlabel('Epochs')
    plt.ylabel('Training Error')
    plt.title('Perceptron Training Convergence')
    plt.grid(True)
    plt.show()