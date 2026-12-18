from perceptron import Perceptron
from data_utils import generate_data
from visualization import plot_decision_boundary, plot_training_history
from metrics import accuracy_score, confusion_matrix

def main():
    # Generate and split data
    X_train, X_test, y_train, y_test = generate_data(n_samples=200)
    
    # Initialize and train perceptron
    ppn = Perceptron(learning_rate=0.1, n_epochs=50)
    ppn.fit(X_train, y_train)
    
    # Evaluate
    y_pred = ppn.predict(X_test)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Visualize results
    plot_decision_boundary(X_train, y_train, ppn)
    plot_training_history(ppn)

if __name__ == "__main__":
    main()