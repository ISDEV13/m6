# MNIST - Reconnaissance de chiffres manuscrits

Application complète de reconnaissance de chiffres MNIST avec réentraînement continu basé sur les corrections utilisateurs.

---

## Prérequis

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installé et lancé

---

## Architecture

| Service | Rôle | Port |
|---|---|---|
| **backend** | API FastAPI — prédiction et corrections | `8000` |
| **frontend** | Interface Streamlit — dessin et correction | `8501` |
| **prefect** | Worker — réentraînement automatique | — |
| **prefect-server** | UI Prefect — suivi des flows | `4200` |
| **mlflow** | UI MLflow — suivi des entraînements | `5050` |

---

## Installation et lancement

### 1. Construire l'image de base

L'image de base contient TensorFlow, MLflow et les dépendances lourdes communes.  
Elle doit être construite **en premier**, avant les autres services.

```bash
docker build -f docker/base.Dockerfile -t mnist-base:latest .
```

### 2. Construire tous les services

```bash
docker compose build
```

### 3. Entraîner le modèle

Le modèle doit être entraîné une première fois avant de lancer l'application.  
Le résultat est sauvegardé dans le volume Docker `outputs`.

```bash
docker compose run --rm backend python main.py
```

> Cette étape prend environ 10 à 20 minutes selon la machine.

### 4. Lancer tous les services

```bash
docker compose up -d
```

---

## Accès aux services

| Service | URL |
|---|---|
| Interface Streamlit | http://localhost:8501 |
| API FastAPI (docs) | http://localhost:8000/docs |
| UI Prefect | http://localhost:4200 |
| UI MLflow | http://localhost:5050 |

---

## Accès détaillé aux interfaces

### Streamlit — http://localhost:8501

Interface principale de l'application.

- **Sidebar gauche** : liste des modèles disponibles, sélection et chargement
- **Canvas** : zone de dessin pour écrire un chiffre à la souris
- **Bouton Prédire** : envoie l'image au backend et affiche le résultat
- **Graphique** : probabilités pour chaque chiffre 0-9
- **Légende** : nom du modèle qui a effectué la prédiction
- **Correction** : selectbox + bouton pour envoyer une correction si la prédiction est fausse

---

### Prefect — http://localhost:4200

Interface de suivi des flows de réentraînement.

- **Flows** : liste des flows définis (`mnist-retraining`)
- **Deployments** : le déploiement `mnist-retraining-every-hour` avec son planning
- **Runs** : historique de tous les runs avec leur statut (Success / Failed)
- **Bouton Run** (en haut à droite d'un déploiement) : déclenche un run manuel immédiat
- **Logs** : cliquer sur un run pour voir les logs détaillés étape par étape

> Si l'UI affiche "Can't connect to Server API", redémarre le service :
> ```bash
> docker compose restart prefect-server
> ```

---

### MLflow — http://localhost:5050

Interface de suivi des expériences d'entraînement.

- **Experiments** (colonne gauche) : sélectionner `mnist-cnn` pour voir tous les runs
- **Runs** : chaque ligne = un entraînement ou fine-tuning, avec date et métriques
- **Colonnes** : `loss`, `accuracy`, `val_loss`, `val_accuracy` à la dernière epoch
- **Cliquer sur un run** : voir les hyperparamètres (`epochs`, `batch_size`, `save_path`), les métriques par epoch en graphique, et l'artefact (fichier `.keras`)
- **Comparer** : cocher plusieurs runs + bouton **Compare** pour voir les courbes côte à côte

> Si aucun run n'apparaît, lancer la migration depuis les anciens fichiers :
> ```bash
> docker compose exec backend mlflow migrate-filestore --from-uri outputs/mlruns --to-uri sqlite:///outputs/mlruns.db
> ```

---

## Utilisation

### Prédire un chiffre
1. Ouvrir http://localhost:8501
2. Dessiner un chiffre dans le canvas
3. Cliquer **Prédire**
4. Le graphique affiche les probabilités pour chaque chiffre (0-9)

### Corriger une prédiction
1. Après une prédiction, sélectionner le bon chiffre dans le selectbox
2. Cliquer **Envoyer la correction**
3. La correction est sauvegardée en base SQLite

### Changer de modèle
1. Dans la **sidebar** à gauche, sélectionner un modèle dans la liste
2. Cliquer **Charger ce modèle**
3. Les prédictions suivantes utilisent ce modèle

### Réentraînement automatique
Prefect vérifie **toutes les heures** si au moins **5 nouvelles corrections** ont été soumises.  
Si le seuil est atteint, il fine-tune le modèle le plus récent sur les corrections et sauvegarde une nouvelle version.

Pour déclencher un run manuellement :
```bash
docker compose exec prefect prefect deployment run 'mnist-retraining/mnist-retraining-every-hour'
```

Ou depuis l'UI Prefect : http://localhost:4200 → déploiement → bouton **Run**.

---

## Commandes utiles

### Voir les logs en temps réel
```bash
docker compose logs -f
```

### Voir les logs d'un service spécifique
```bash
docker compose logs backend -f
docker compose logs prefect -f
```

### Vérifier l'état des conteneurs
```bash
docker compose ps
```

### Arrêter les services
```bash
docker compose down
```

### Arrêter et supprimer les données (modèles, DB, corrections)
```bash
docker compose down --volumes
```

### Rebuilder un seul service après modification du code
```bash
docker compose up -d --build backend
docker compose up -d --build frontend
docker compose up -d --build prefect
```

### Recharger le modèle le plus récent dans le backend
```bash
curl -X POST http://localhost:8000/reload
```

### Migrer les anciens runs MLflow vers SQLite (si nécessaire)
```bash
docker compose exec backend mlflow migrate-filestore --from-uri outputs/mlruns --to-uri sqlite:///outputs/mlruns.db
```

### Inspecter la base de corrections
```bash
docker compose exec backend sqlite3 outputs/corrections.db "SELECT * FROM corrections;"
```
