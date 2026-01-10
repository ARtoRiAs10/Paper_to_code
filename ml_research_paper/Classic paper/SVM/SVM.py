################### using scikit-learn
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

class SVMClassifier:
    def __init__(self, kernel='linear', C=1.0, gamma='scale'):
        """
        Initialize the SVM classifier.
        :param kernel: Kernel type ('linear', 'rbf', 'poly', etc.)
        :param C: Regularization parameter
        :param gamma: Kernel coefficient for 'rbf' and 'poly'
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.model = SVC(kernel=self.kernel, C=self.C, gamma=self.gamma)

    def preprocess_data(self, X, y, test_size=0.2, random_state=42):
        """
        Preprocess the data: split into train/test sets and standardize features.
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        return X_train, X_test, y_train, y_test

    def train(self, X_train, y_train):
        """
        Train the SVM model.
        """
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        """
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        return accuracy, report

# Example usage
if __name__ == "__main__":
    # Load dataset
    iris = datasets.load_iris()
    X, y = iris.data, iris.target

    # Initialize SVM classifier
    svm = SVMClassifier(kernel='rbf', C=1.0, gamma='scale')

    # Preprocess data
    X_train, X_test, y_train, y_test = svm.preprocess_data(X, y)

    # Train the model
    svm.train(X_train, y_train)

    # Evaluate the model
    accuracy, report = svm.evaluate(X_test, y_test)
    print(f"Accuracy: {accuracy:.2f}")
    print("Classification Report:\n", report)