from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from random_forest import RandomForestClassifier

#Load data
data = load_iris()
X, y = data.data, data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state= 42)


# Train and evaluate
rf = RandomForestClassifier(n_estimators=100,max_depth=2, max_features='sqrt')
rf.fit(X_train, y_train)
preds = rf.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")
print(f"OOB Score: {rf.oob_score_:.4f}")
