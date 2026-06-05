
import os
import numpy as np
import mlflow
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs('graphiques', exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///outputs/mlruns.db")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("mnist-cnn")


def log_params(epochs, batch_size):
    mlflow.log_params({
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "adam",
        "loss": "categorical_crossentropy",
        "seed": SEED,
    })


def log_metrics(history):
    has_val = "val_loss" in history.history
    for step, (loss, acc) in enumerate(zip(
        history.history["loss"],
        history.history["accuracy"],
    )):
        metrics = {"loss": loss, "accuracy": acc}
        if has_val:
            metrics["val_loss"] = history.history["val_loss"][step]
            metrics["val_accuracy"] = history.history["val_accuracy"][step]
        mlflow.log_metrics(metrics, step=step)


def log_model_summary(model):
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    summary_path = "outputs/model_summary.txt"
    os.makedirs("outputs", exist_ok=True)
    with open(summary_path, "w") as f:
        f.write("\n".join(lines))
    mlflow.log_artifact(summary_path)


def log_model_artifact(model_path):
    mlflow.log_artifact(model_path)

# chargement MNIST 28x28 (pour l'EDA et le CNN)
(X_train_28, y_train_28), (X_test_28, y_test_28) = tf.keras.datasets.mnist.load_data()


X_train_cnn = X_train_28.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test_cnn  = X_test_28.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# one-hot encoding
y_train_cnn = to_categorical(y_train_28, 10)
y_test_cnn  = to_categorical(y_test_28, 10)



def create_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(28, 28, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ], name='CNN_MNIST')

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_model(model, X_train, y_train, epochs=20, batch_size=128, save_path=None, validation_split=0.1):
    # save_path permet de sauvegarder sous un nom personnalisé (ex: versions fine-tuning)
    # Par défaut on écrase le modèle principal
    if save_path is None:
        save_path = "outputs/model/cnn_mnist.keras"

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    with mlflow.start_run():
        log_params(epochs, batch_size)
        mlflow.log_param("save_path", save_path)

        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1,
        )

        log_metrics(history)
        log_model_summary(model)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save(save_path)
        log_model_artifact(save_path)
        print(f"Modèle sauvegardé : {save_path}")

    return history



