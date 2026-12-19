import numpy as np

class RegressionStump:
    """A decision stump (depth-1 tree) for regression"""
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.left_val = None   # Mean value for samples <= threshold
        self.right_val = None  # Mean value for samples > threshold

    def fit(self, X, y):
        best_mse = float('inf')
        n_features = X.shape[1]

        # Find the best split across all features
        for feature_idx in range(n_features):
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                # Split data based on current feature and threshold
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue  # Skip invalid splits
                
                # Calculate mean values for both sides
                left_mean = np.mean(y[left_mask])
                right_mean = np.mean(y[right_mask])
                
                # Calculate MSE for this split
                mse = (np.sum((y[left_mask] - left_mean)**2) +
                       np.sum((y[right_mask] - right_mean)**2)) / len(y)
                
                # Update best split if current is better
                if mse < best_mse:
                    best_mse = mse
                    self.feature_idx = feature_idx
                    self.threshold = threshold
                    self.left_val = left_mean
                    self.right_val = right_mean

    def predict(self, X):
        """Predict values based on learned split"""
        predictions = np.zeros(X.shape[0])
        left_mask = X[:, self.feature_idx] <= self.threshold
        predictions[left_mask] = self.left_val
        predictions[~left_mask] = self.right_val
        return predictions

class GradientBoostingRegressor:
    """Gradient Boosting Machine for regression"""
    def __init__(self, n_estimators=100, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.trees = []
        self.initial_pred = None

    def fit(self, X, y):
        # Initial prediction (mean of target)
        self.initial_pred = np.mean(y)
        current_pred = np.full(y.shape, self.initial_pred)
        
        for _ in range(self.n_estimators):
            # Compute pseudo-residuals (negative gradient for MSE)
            residuals = y - current_pred
            
            # Fit a decision stump to residuals
            tree = RegressionStump()
            tree.fit(X, residuals)
            
            # Update predictions with scaled tree output
            current_pred += self.learning_rate * tree.predict(X)
            
            # Store the tree
            self.trees.append(tree)

    def predict(self, X):
        """Make predictions by summing all tree predictions"""
        y_pred = np.full(X.shape[0], self.initial_pred)
        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred

# Example usage
if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import train_test_split

    # Generate synthetic data
    X, y = make_regression(n_samples=1000, n_features=10, noise=0.5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train model
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1)
    gb.fit(X_train, y_train)

    # Make predictions and evaluate
    train_pred = gb.predict(X_train)
    test_pred = gb.predict(X_test)
    
    print(f"Train MSE: {mean_squared_error(y_train, train_pred):.2f}")
    print(f"Test MSE: {mean_squared_error(y_test, test_pred):.2f}")