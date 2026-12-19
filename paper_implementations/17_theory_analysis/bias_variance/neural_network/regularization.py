import numpy as np

def l2_regularization(weights, reg_lambda):
    return 0.5 * reg_lambda * np.sum(weights**2)

def l2_regularization_derivative(weights, reg_lambda):
    return reg_lambda * weights