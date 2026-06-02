from prefect import flow, task
from prefect.logging import get_run_logger
import random
import os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PREFECT_API_URL", "http://127.0.0.1:4200/api")

@task(retries=2, retry_delay_seconds=5)  # retry rapide
def check_random(number: float) -> None:
    """
    Simule un test de performance.
    Lève une exception si number < 0.5 → déclenche les retries.
    """
    logger = get_run_logger()
    logger.info(f"Nombre tiré : {number:.4f}")

    if number < 0.5:
        logger.warning("Dérive détectée — lancement du ré-entraînement...")
        raise ValueError(f"Modèle en dérive (score={number:.4f} < 0.5) : ré-entraînement requis")

    logger.info("Ok — le modèle est stable.")


@flow(name="random-check-flow", log_prints=True)
def random_check_flow() -> None:
    logger = get_run_logger()
    nombre = random.random()
    logger.info(f"Démarrage du pipeline — valeur générée : {nombre:.4f}")

    try:
        check_random(nombre)
    except Exception as e:
        # Toutes les tentatives (1 + 2 retries) ont échoué
        logger.error(f"Ré-entraînement déclenché après épuisement des retries : {e}")



if __name__ == "__main__":


    random_check_flow.serve(
        name="random-check-every-30s",
        interval=30,
    )