import numpy as np

def dirichlet_sample(alpha, size):
    return np.random.dirichlet(alpha, size)

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)