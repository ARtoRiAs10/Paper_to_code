###################### Tensorflow/Keras


import tensorflow as tf

# Create a dropout layer with dropout rate 0.5
dropout_layer = tf.keras.layers.Dropout(rate=0.5)

# Input data (batch of 4 samples, each with 3 features)
X = tf.constant([[1.0, 2.0, 3.0],
                 [4.0, 5.0, 6.0],
                 [7.0, 8.0, 9.0],
                 [10.0, 11.0, 12.0]])

# Forward pass during training
output_train = dropout_layer(X, training=True)
print("Output during training:\n", output_train.numpy())

# Forward pass during inference
output_test = dropout_layer(X, training=False)
print("Output during inference:\n", output_test.numpy())