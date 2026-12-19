"""Toy datasets for the No-Free-Lunch demonstration (pure NumPy)."""
import numpy as np


def generate_dataset1():
    """Linearly separable data."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def generate_dataset2():
    """Non-linearly separable data (XOR pattern)."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    return X, y


if __name__ == "__main__":
    import pandas as pd
    X1, y1 = generate_dataset1()
    X2, y2 = generate_dataset2()
    pd.DataFrame(X1, columns=["feature1", "feature2"]).to_csv("data/dataset1.csv", index=False)
    pd.Series(y1).to_csv("data/dataset1_labels.csv", index=False)
    pd.DataFrame(X2, columns=["feature1", "feature2"]).to_csv("data/dataset2.csv", index=False)
    pd.Series(y2).to_csv("data/dataset2_labels.csv", index=False)
