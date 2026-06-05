# ─── PREFECT WORKER ───────────────────────────────────────────────────────────
#
# On hérite de l'image de base → TensorFlow, MLflow, NumPy déjà présents.
# Prefect a besoin de TF pour appeler les fonctions de model_def.py (réentraînement).
#
# Le code du backend (model_def.py) n'est PAS copié ici.
# Il est monté en volume depuis docker-compose :
#   ./backend → /app/backend
# Ainsi, si on modifie model_def.py, pas besoin de rebuilder cette image.
# ──────────────────────────────────────────────────────────────────────────────
FROM mnist-base:latest

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# /app/backend est le dossier monté en volume (voir docker-compose).
# En l'ajoutant au PYTHONPATH, Python peut faire :
#   from model_def import create_model, train_model
# sans que le code soit physiquement copié dans cette image.
ENV PYTHONPATH=/app/backend

CMD ["python", "flow.py"]
