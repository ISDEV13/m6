import os

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

(X_train_28, y_train_28), (X_test_28, y_test_28) = tf.keras.datasets.mnist.load_data()

X_train_cnn = X_train_28.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test_cnn  = X_test_28.reshape(-1, 28, 28, 1).astype("float32") / 255.0

y_train_cnn = to_categorical(y_train_28, 10)
y_test_cnn  = to_categorical(y_test_28, 10)

from model_def import create_model, train_model

MODEL_PATH = "outputs/model/cnn_mnist.keras"

if os.path.exists(MODEL_PATH):
    print(f"Modele trouve : {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print("Aucun modele trouve, creation et entrainement...")
    model = create_model()
    train_model(model, X_train_cnn, y_train_cnn)
