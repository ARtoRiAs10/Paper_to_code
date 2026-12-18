from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Using Scikit-Learn's MLPClassifier
mlp = MLPClassifier(hidden_layer_sizes=(5,), max_iter=10000, alpha=0.01, solver='sgd', learning_rate_init=0.01, random_state=42)
mlp.fit(X_train, y_train.ravel())

# Predict and evaluate
y_pred_sklearn = mlp.predict(X_test)
print(f"Scikit-Learn Accuracy: {accuracy_score(y_test, y_pred_sklearn)}")