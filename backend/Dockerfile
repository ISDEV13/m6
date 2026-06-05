# ─── BACKEND FASTAPI ──────────────────────────────────────────────────────────
#
# On hérite de l'image de base qui contient déjà TensorFlow, MLflow, NumPy...
# "FROM mnist-base:latest" signifie : pars de cette image et ajoute par-dessus.
# Il faut avoir construit l'image de base avant ce Dockerfile (voir Makefile).
# ──────────────────────────────────────────────────────────────────────────────
FROM mnist-base:latest

WORKDIR /app

# On installe uniquement les dépendances spécifiques au backend.
# TensorFlow, MLflow, etc. sont déjà présents via l'image de base.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# On copie le code source du backend dans le conteneur.
# Ce COPY vient APRÈS pip install pour profiter du cache Docker :
# si on ne change que le code, on ne réinstalle pas les packages.
COPY . .

# PYTHONPATH indique à Python où chercher les modules.
# Avec PYTHONPATH=/app, "from model_def import ..." fonctionne
# depuis n'importe quel fichier dans le conteneur.
ENV PYTHONPATH=/app

# Uvicorn est le serveur ASGI qui sert l'application FastAPI (api.py).
# --host 0.0.0.0 : écoute sur toutes les interfaces réseau du conteneur.
#   Sans ça, l'app n'écoute que sur localhost INTERNE au conteneur,
#   et docker-compose ne peut pas y accéder depuis l'extérieur.
# --port 8000 : port interne (mappé vers l'hôte dans docker-compose).
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
