import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class AdaBoost:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.estimators = []
        self.estimator_weights = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        weights = np.ones(n_samples) / n_samples

        for _ in range(self.n_estimators):
            # Train a weak classifier (Decision Stump)
            clf = DecisionTreeClassifier(max_depth=1)
            clf.fit(X, y, sample_weight=weights)
            y_pred = clf.predict(X)

            # Calculate the error
            error = np.sum(weights * (y_pred != y))

            # Calculate the estimator weight
            alpha = 0.5 * np.log((1 - error) / (error + 1e-10))

            # Update weights
            weights *= np.exp(-alpha * y * y_pred)
            weights /= np.sum(weights)

            # Save the classifier and its weight
            self.estimators.append(clf)
            self.estimator_weights.append(alpha)

    def predict(self, X):
        classifier_predictions = np.array([clf.predict(X) for clf in self.estimators])
        weighted_predictions = np.dot(self.estimator_weights, classifier_predictions)
        return np.sign(weighted_predictions)

if __name__ == "__main__":
    # Example usage
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    y = np.where(y == 0, -1, 1)  # Convert labels to -1 and 1
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    adaboost = AdaBoost(n_estimators=50)
    adaboost.fit(X_train, y_train)
    y_pred = adaboost.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
