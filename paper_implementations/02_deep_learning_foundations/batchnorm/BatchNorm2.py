############################ Tensorflow Implementation

import tensorflow as tf
from tensorflow.keras.layers import Dense, BatchNormalization

# Define a model with BatchNorm
model = tf.keras.Sequential([
    Dense(64, input_shape=(128,)),
    BatchNormalization(),
    tf.keras.layers.ReLU(),
    Dense(10)
])

# Example usage
input_data = tf.random.normal((32, 128))  # Batch of 32 samples, each with 128 features
output = model(input_data)
print(output.shape)  # Output shape: (32, 10)