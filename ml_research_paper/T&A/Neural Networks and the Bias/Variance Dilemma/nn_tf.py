import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Define the model
model = Sequential([
    Dense(5, input_dim=10, activation='sigmoid'),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='sgd', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10000, batch_size=10, verbose=0)

# Evaluate the model
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"TensorFlow/Keras Accuracy: {acc}")