
import pandas as pd
from algorithms.decision_tree import DecisionTree
from algorithms.knn import KNN

# Load datasets
X1 = pd.read_csv("data/dataset1.csv")
y1 = pd.read_csv("data/dataset1_labels.csv").squeeze()
X2 = pd.read_csv("data/dataset2.csv")
y2 = pd.read_csv("data/dataset2_labels.csv").squeeze()

# Initialize algorithms
dt = DecisionTree()
knn = KNN()

# Train and evaluate on dataset 1
dt.train(X1, y1)
knn.train(X1, y1)
dt_acc1 = dt.evaluate(X1, y1)
knn_acc1 = knn.evaluate(X1, y1)

# Train and evaluate on dataset 2
dt.train(X2, y2)
knn.train(X2, y2)
dt_acc2 = dt.evaluate(X2, y2)
knn_acc2 = knn.evaluate(X2, y2)

# Print results
print("Dataset 1 Results:")
print(f"Decision Tree Accuracy: {dt_acc1:.2f}")
print(f"KNN Accuracy: {knn_acc1:.2f}")

print("\nDataset 2 Results:")
print(f"Decision Tree Accuracy: {dt_acc2:.2f}")
print(f"KNN Accuracy: {knn_acc2:.2f}")