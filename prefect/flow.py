import os
import sqlite3
from datetime import timedelta

import numpy as np
import tensorflow as tf
from PIL import Image
from prefect import flow, task
from prefect.logging import get_run_logger
from tensorflow.keras.utils import to_categorical

# train_model contient déjà le tracking MLflow — on le réutilise directement.
# L'import déclenche le chargement de MNIST (module-level dans model_def) mais
# c'est acceptable : les données sont cachées localement après le premier téléchargement.
from model_def import train_model

DB_PATH = os.getenv("DB_PATH", "outputs/corrections.db")
THRESHOLD = 5  # Nombre de nouvelles corrections pour déclencher un réentraînement


@task
def count_new_corrections() -> int:
    """Compte les corrections pas encore utilisées pour réentraîner."""
    try:
        conn = sqlite3.connect(DB_PATH)
        count = conn.execute(
            "SELECT COUNT(*) FROM corrections WHERE retrained = 0"
        ).fetchone()[0]
        conn.close()
        return count
    except sqlite3.OperationalError:
        # La table n'existe pas encore (aucune correction envoyée)
        return 0


@task
def load_new_corrections():
    """
    Charge les images et labels des corrections non traitées.
    Retourne (images, labels) sous forme de tableaux numpy prêts pour le modèle.
    """
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT path, label FROM corrections WHERE retrained = 0"
    ).fetchall()
    conn.close()

    images, labels = [], []
    for path, label in rows:
        img = Image.open(path).convert("L").resize((28, 28))
        arr = np.array(img, dtype="float32") / 255.0
        images.append(arr)
        labels.append(label)

    # reshape en (N, 28, 28, 1) pour correspondre au format attendu par le CNN
    return np.array(images).reshape(-1, 28, 28, 1), np.array(labels)


@task
def retrain(correction_images, correction_labels):
    """
    Charge le modèle existant, le fine-tune sur les corrections,
    puis sauvegarde une nouvelle version numérotée.
    On ne repart pas de zéro — on ajuste les poids déjà appris.
    """
    logger = get_run_logger()

    model_dir = "outputs/model"
    if not os.path.exists(model_dir):
        logger.error("Dossier outputs/model introuvable.")
        return
    candidates = [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".keras")]
    if not candidates:
        logger.error("Aucun modèle trouvé dans outputs/model.")
        return
    model_path = max(candidates, key=os.path.getmtime)
    logger.info(f"Modèle de base : {os.path.basename(model_path)}")

    # Charge le modèle le plus récent avec tous ses poids
    model = tf.keras.models.load_model(model_path)

    # Convertit les labels entiers en one-hot pour correspondre à la loss du modèle
    correction_labels_oh = to_categorical(correction_labels, 10)

    logger.info(f"Fine-tuning sur {len(correction_images)} corrections...")

    # Calcule le prochain numéro de version
    model_dir = "outputs/model"
    existing_versions = [f for f in os.listdir(model_dir) if f.endswith(".keras")]
    version = len(existing_versions) + 1
    new_path = os.path.join(model_dir, f"cnn_mnist_v{version}.keras")

    # train_model gère MLflow (params, metrics, artefact) et sauvegarde le modèle
    # On passe save_path pour versionner au lieu d'écraser le modèle principal
    train_model(
        model,
        correction_images,
        correction_labels_oh,
        epochs=10,
        batch_size=min(len(correction_images), 32),
        save_path=new_path,
        validation_split=0.0,
    )

    logger.info(f"Nouveau modèle sauvegardé : {new_path}")


@task
def mark_as_retrained():
    """Marque les corrections utilisées pour ne pas les retraiter au prochain cycle."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE corrections SET retrained = 1 WHERE retrained = 0")
    conn.commit()
    conn.close()


@flow(name="mnist-retraining")
def retraining_flow():
    logger = get_run_logger()

    count = count_new_corrections()
    logger.info(f"Corrections en attente : {count}/{THRESHOLD}")

    if count >= THRESHOLD:
        logger.info("Seuil atteint — lancement du réentraînement.")
        images, labels = load_new_corrections()
        retrain(images, labels)
        mark_as_retrained()
    else:
        logger.info("Pas assez de corrections, on attend le prochain cycle.")


if __name__ == "__main__":
    # Lance le flow toutes les minutes.
    # Prefect gère le scheduling en interne — pas besoin de cron externe.
    retraining_flow.serve(
        name="mnist-retraining-every-minute",
        interval=timedelta(minutes=60),
    )
