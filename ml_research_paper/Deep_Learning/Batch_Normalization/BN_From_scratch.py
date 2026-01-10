import numpy as np

class BatchNorm:
    def __init__(self, num_features, eps=1e-5, momentum=0.9):
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones(num_features)  # Scale parameter
        self.beta = np.zeros(num_features)  # Shift parameter
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x, training=True):
        if training:
            # Compute mean and variance for the current batch
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)

            # Update running mean and variance
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * batch_mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * batch_var

            # Normalize the batch
            x_hat = (x - batch_mean) / np.sqrt(batch_var + self.eps)
        else:
            # Use running mean and variance during inference
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)

        # Scale and shift
        y = self.gamma * x_hat + self.beta
        return y

    def __call__(self, x, training=True):
        return self.forward(x, training)