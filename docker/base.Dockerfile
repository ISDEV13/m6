# ─── IMAGE DE BASE COMMUNE ────────────────────────────────────────────────────
#
# Cette image n'est pas lancée directement — elle sert de socle.
# Backend et Prefect font "FROM mnist-base:latest" pour en hériter.
#
# Pourquoi une image de base ?
#   TensorFlow pèse ~1 Go à installer. Sans image parente, chaque service
#   l'installe séparément → deux layers identiques, deux fois le temps de build.
#   Avec une image parente, le layer TF est construit une seule fois et réutilisé.
#
# Pourquoi python:3.11-slim ?
#   "slim" = image minimale sans compilateurs (gcc, make...) ni docs inutiles.
#   On installe uniquement ce dont on a besoin via pip.
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# On copie UNIQUEMENT le fichier de dépendances avant le code source.
#
# Docker construit les images par couches (layers) et met chaque layer en cache.
# Si on copie d'abord tout le code (COPY . .), le moindre changement de code
# invalide le cache du pip install → rebuild long à chaque modification.
# En copiant requirements.txt seul en premier, le layer "pip install" n'est
# recalculé que si les dépendances changent réellement.
COPY docker/requirements.base.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.base.txt
    # --no-cache-dir : pip ne stocke pas le cache dans l'image → image plus légère
