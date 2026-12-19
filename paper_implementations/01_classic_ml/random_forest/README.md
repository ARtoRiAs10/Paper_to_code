# Random Forest

Breiman 2001: random forests (bagged decision trees with feature subsampling).

- `decision_tree.py`: `Node`, `DecisionTreeClassifier` (Gini impurity)
- `random_forest.py`: `RandomForestClassifier` (bootstrap sampling, random
  feature subsets, majority vote)
- `test_model.py`: decision tree & random forest accuracy on separable data
- Run: `cd paper_implementations/01_classic_ml/random_forest && pytest test_model.py -v`
