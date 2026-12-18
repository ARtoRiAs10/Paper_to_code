import numpy as np
from decision_tree import DecisionTreeClassifier

class RandomForestClassifier:
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, max_features='sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []
        self.oob_score_ = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.n_classes = len(np.unique(y))
        self.trees = []

        # Determine max_features
        if self.max_features == 'sqrt':
            max_features = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            max_features = int(np.log2(n_features))
        elif isinstance(self.max_features, (int, float)):
            max_features = self.max_features
        else:
            max_features = n_features

        # OOB storage
        oob_predictions = np.zeros((n_samples, self.n_classes))
        oob_counts = np.zeros(n_samples)

        for _ in range(self.n_estimators):
            # Bootstrap sample
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[idxs], y[idxs]
            oob_idxs = ~np.isin(np.arange(n_samples), idxs)

            # Grow tree
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

            # OOB predictions
            if oob_idxs.any():
                preds = tree.predict(X[oob_idxs])
                for i, idx in enumerate(np.where(oob_idxs)[0]):
                    oob_predictions[idx, preds[i]] += 1
                    oob_counts[idx] += 1

        # Calculate OOB score
        valid_oob = oob_counts > 0
        if np.any(valid_oob):
            oob_pred = np.argmax(oob_predictions[valid_oob], axis=1)
            self.oob_score_ = np.mean(oob_pred == y[valid_oob])

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=tree_preds)