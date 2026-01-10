import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt


# Hyperparamaeters
latent_dim = 100
batch_size = 128
epochs = 50
img_shape = (28,28, 1)

#Load and preprocess data

()


#Generator model
def build_generator():
    model = keras.Sequential([
        keras.layers.Dense(256, input_dim = latent_dim),
        keras.layers.LeakyReLU(alpha=0.2),
        

    ])