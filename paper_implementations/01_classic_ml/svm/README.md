# Support Vector Machines

Cortes & Vapnik 1995: support-vector networks (margin maximisation + kernels).

- `SVM.py`: `SVMClassifier` (scikit-learn SVC wrapper: preprocess, train, evaluate)
- `SVM2.py`: additional reference implementation
- `test_model.py`: preprocessing shapes, train/evaluate on separable data
  (requires optional `scikit-learn`)
- Run: `cd paper_implementations/01_classic_ml/svm && pytest test_model.py -v`
