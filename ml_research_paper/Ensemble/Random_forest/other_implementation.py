#### Using scikit-learn

from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier(n_estimators=100, max_depth=2, max_features='sqrt', oob_score=True)
clf.fit(X_train, y_train)
print(f"Sklearn OOB Score: {clf.oob_score_:.4f}")