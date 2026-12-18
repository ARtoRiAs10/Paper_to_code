################ XGBoost implementation

import xgboost as xgb

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    'objective': 'binary:logistic',
    'max_depth': 1,
    'eta': 0.1,
    'eval_metric': 'error'
}

model = xgb.train(params, dtrain, num_boost_round=50)
y_pred = model.predict(dtest)
y_pred = np.where(y_pred > 0.5, 1, -1)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")