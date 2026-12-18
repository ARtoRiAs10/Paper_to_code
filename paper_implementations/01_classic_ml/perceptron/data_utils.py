import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

def generate_data(n_samples=100, n_features=2, test_size=0.2, random_state=42):
    """
    Generate synthetic linearly separable data
    
    Returns:
    - X_train, X_test, y_train, y_test
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=2,
        n_redundant=0,
        n_classes=2,
        random_state=random_state,
        class_sep=3
    )
    y = np.where(y == 0, -1, 1)  # Convert to -1/1 labels
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def add_bias(X):
    """Add bias term to feature matrix"""
    return np.c_[X, np.ones(X.shape[0])]