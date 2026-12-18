def accuracy_score(y_true, y_pred):
    """Calculate classification accuracy"""
    return np.mean(y_true == y_pred)

def confusion_matrix(y_true, y_pred):
    """Compute confusion matrix"""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == -1) & (y_pred == -1))
    fp = np.sum((y_true == -1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == -1))
    return np.array([[tp, fp], [fn, tn]])