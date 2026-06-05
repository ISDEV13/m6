# ─── MAKEFILE ─────────────────────────────────────────────────────────────────
#
# Pourquoi un Makefile ?
#   docker-compose ne sait pas qu'il faut construire l'image de base AVANT
#   les autres images. Le Makefile garantit le bon ordre.
#
# Commandes disponibles :
#   make build  → construit la base puis tous les services
#   make up     → build + démarre tous les conteneurs
#   make down   → arrête et supprime les conteneurs
#   make logs   → affiche les logs en temps réel
# ──────────────────────────────────────────────────────────────────────────────

.PHONY: build up down logs

# Étape 1 : construire l'image de base (mnist-base:latest)
#   -f docker/base.Dockerfile : chemin du Dockerfile de base
#   -t mnist-base:latest      : nom et tag de l'image résultante
#   .                         : contexte de build = racine du projet
#                               (nécessaire pour accéder à docker/requirements.base.txt)
#
# Étape 2 : construire les images des services (backend, prefect)
#   Ces Dockerfiles font "FROM mnist-base:latest" → doit exister avant
build:
	docker build -f docker/base.Dockerfile -t mnist-base:latest .
	docker compose build

# Lance tous les conteneurs après les avoir construits
# -d : détaché (les conteneurs tournent en arrière-plan)
up: build
	docker compose up -d

# Arrête et supprime les conteneurs (les volumes nommés sont conservés)
# Ajoute --volumes pour supprimer aussi les données (modèle, DB...)
down:
	docker compose down

# Affiche les logs de tous les conteneurs en temps réel
# Ctrl+C pour quitter
logs:
	docker compose logs -f
