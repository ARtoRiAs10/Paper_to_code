# data/generate_data.py
import numpy as np
import pandas as pd

def generate_dataset1():
    # Linearly separable data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return pd.DataFrame(X, columns=["feature1", "feature2"]), pd.Series(y)

def generate_dataset2():
    # Non-linearly separable data (XOR pattern)
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    return pd.DataFrame(X, columns=["feature1", "feature2"]), pd.Series(y)

# Save datasets
X1, y1 = generate_dataset1()
X2, y2 = generate_dataset2()
X1.to_csv("data/dataset1.csv", index=False)
y1.to_csv("data/dataset1_labels.csv", index=False)
X2.to_csv("data/dataset2.csv", index=False)
y2.to_csv("data/dataset2_labels.csv", index=False)