# Architecture du projet — MNIST MLOps

## Vue d'ensemble

Ce projet est un pipeline MLOps complet pour la reconnaissance de chiffres manuscrits (MNIST).
Il couvre l'entraînement, le suivi d'expériences, la mise en production, la collecte de feedback utilisateur et le réentraînement automatique.

```
┌─────────────────────────────────────────────────────────────────┐
│                        docker-compose                           │
│                                                                 │
│  ┌──────────┐    HTTP     ┌──────────┐    volume    ┌────────┐  │
│  │ Frontend │──/predict──▶│ Backend  │◀─────────────│Trainer │  │
│  │ :8501    │             │ :8000    │  shared_data │ :5000  │  │
│  └────┬─────┘             └──────────┘              └───┬────┘  │
│       │ corrections                                     │       │
│       │ (CSV + images)                             MLflow UI    │
│       ▼                                                 │       │
│  shared_data                                      http://       │
│  volume                                           localhost:5000 │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────┐  ┌─────────────────────────────────────────────┐  │
│  │  Prefect │  │              Prefect Flow (worker)          │  │
│  │ Server   │  │  toutes les heures : lit les corrections,   │  │
│  │ :4200    │  │  fine-tune le modèle si seuil atteint       │  │
│  └──────────┘  └─────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Services

### 1. Backend — FastAPI (`backend/main.py`, port 8000)

**Rôle :** Servir le modèle CNN entraîné via une API REST.

**Endpoints :**
- `GET /health` → vérifie que le service est vivant
- `POST /predict` → reçoit une image, retourne la prédiction

**Fonctionnement :**
1. Au démarrage, tente de charger `outputs/model/cnn_mnist.keras` (chargement paresseux)
2. À chaque requête `/predict` :
   - Reçoit l'image en upload
   - La convertit en niveaux de gris, redimensionne à 28×28
   - Normalise les pixels (÷ 255)
   - Passe l'image dans le CNN
   - Retourne la classe prédite + confiance + probabilités pour les 10 chiffres

---

### 2. Trainer — Entraînement initial (`backend/create_train_model.py`, port 5000)

**Rôle :** Entraîner le modèle CNN depuis zéro avec recherche d'hyperparamètres, puis logger tout dans MLflow.

**Séquence (déclenchée par `start_trainer.sh`) :**

```
start_trainer.sh
  │
  ├─ 1. Démarre MLflow server (port 5000, backend SQLite)
  ├─ 2. Attend que MLflow soit prêt (health check)
  └─ 3. Lance create_train_model.py
            │
            ├─ Charge MNIST (60 000 images train / 10 000 test)
            ├─ Recherche Optuna (N essais, défaut=10)
            │     └─ teste des combinaisons de : filters1, filters2,
            │        dense, drop_conv, drop_dense, lr, batch_size
            ├─ Entraînement final (20 epochs max + EarlyStopping)
            └─ MLflow run "initial_training"
                  ├─ log_params : tous les hyperparamètres
                  ├─ log_metrics : accuracy/loss par epoch
                  ├─ log_artifact : training_curves.png
                  ├─ log_artifact : confusion_matrix.png
                  ├─ log_artifact : classification_report.txt
                  ├─ log_artifact : sample_predictions.png
                  └─ log_model : modèle Keras complet
```

**Architecture du CNN :**
```
Input (28×28×1)
  → Conv2D(filters1) + BN + Conv2D(filters1) + MaxPool + Dropout
  → Conv2D(filters2) + BN + Conv2D(filters2) + MaxPool + Dropout
  → Flatten
  → Dense(dense) + BN + Dropout
  → Dense(10, softmax)
```

**Variable d'environnement :** `OPTUNA_TRIALS` (défaut : 10)

---

### 3. MLflow (`start_trainer.sh`, port 5000)

**Rôle :** Suivre et visualiser les expériences d'entraînement.

**Configuration :**
- Backend store : SQLite (`/app/mlflow.db`)
- Expérience : `mnist-cnn`
- UI accessible à `http://localhost:5000`

**Lancer manuellement (sans réentraîner) :**
```bash
docker-compose run --rm -p 5000:5000 trainer \
  mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///app/mlflow.db
```

---

### 4. Frontend — Streamlit (`frontend/main.py`, port 8501)

**Rôle :** Interface utilisateur pour dessiner un chiffre, obtenir une prédiction et corriger les erreurs.

**Fonctionnement :**
1. L'utilisateur dessine un chiffre sur un canvas 280×280
2. Clic sur **Prédire** → image redimensionnée à 28×28, envoyée à `POST /predict`
3. Affichage : chiffre prédit, confiance, barre de probabilités par classe
4. Si la prédiction est fausse, l'utilisateur sélectionne le bon chiffre et clique **Enregistrer**
5. La correction est sauvegardée :
   - Image PNG dans `/data/corrections/images/`
   - Ligne dans `/data/corrections/corrections.csv` (`timestamp, predicted, corrected, image_path`)

---

### 5. Prefect Server (`prefecthq/prefect:3-latest`, port 4200)

**Rôle :** Serveur d'orchestration — héberge l'UI et l'API Prefect.

**UI accessible à :** `http://localhost:4200`

---

### 6. Prefect Flow — Réentraînement automatique (`prefect/flow.py`)

**Rôle :** Surveiller les corrections utilisateur et fine-tuner le modèle si le seuil est atteint.

**Déclenchement :** toutes les heures (`interval=3600`)

**Séquence :**
```
mnist_retrain_flow (toutes les heures)
  │
  ├─ count_corrections()
  │     └─ lit corrections.csv, filtre predicted ≠ corrected
  │
  ├─ Si count < CORRECTION_THRESHOLD (défaut=5) → arrêt
  │
  └─ Si count >= seuil :
        ├─ load_correction_images() → charge les images PNG
        └─ finetune_model()
              ├─ charge cnn_mnist.keras
              ├─ crée un replay buffer MNIST (10× les corrections, max 5000)
              │     → évite le "catastrophic forgetting"
              ├─ entraîne 10 epochs (lr=1e-5, EarlyStopping patience=3)
              ├─ sauvegarde versionnée : cnn_mnist_finetuned_YYYYMMDD_HHMM.keras
              └─ écrase le modèle principal : cnn_mnist.keras
```

**Variables d'environnement :**
- `CORRECTION_THRESHOLD` (défaut : 5)
- `CSV_PATH` (défaut : `/data/corrections/corrections.csv`)
- `MODEL_PATH` (défaut : `/data/model/cnn_mnist.keras`)

---

## Volume partagé `shared_data`

Le volume Docker `shared_data` est le lien entre tous les services.

| Service   | Point de montage  | Ce qu'il lit/écrit                              |
|-----------|-------------------|-------------------------------------------------|
| trainer   | `/app/outputs`    | Écrit le modèle dans `model/cnn_mnist.keras`    |
| backend   | `/app/outputs`    | Lit le modèle depuis `model/cnn_mnist.keras`    |
| frontend  | `/data`           | Écrit corrections dans `corrections/`           |
| flow      | `/data`           | Lit corrections + lit/écrit le modèle           |

```
shared_data (volume Docker)
├── model/
│   ├── cnn_mnist.keras                     ← modèle actif
│   └── cnn_mnist_finetuned_YYYYMMDD.keras  ← versions historiques
└── corrections/
    ├── corrections.csv
    └── images/
        └── 20250101_120000_000000_pred3_true5.png
```

---

## Flux de données complet

```
1. ENTRAÎNEMENT INITIAL
   Trainer → Optuna (recherche HP) → CNN entraîné → shared_data/model/
                                   ↘ MLflow (métriques + artefacts)

2. INFÉRENCE
   Utilisateur → Frontend (canvas) → Backend /predict → CNN → prédiction

3. CORRECTION
   Utilisateur → Frontend (correction) → shared_data/corrections/

4. RÉENTRAÎNEMENT
   Prefect (horaire) → lit corrections → fine-tune CNN → shared_data/model/
   Backend recharge automatiquement le modèle mis à jour
```

---

## Lancer le projet

```powershell
# Tout démarrer
docker-compose up --build

# Entraîner le modèle (première fois ou réentraînement complet)
docker-compose run --rm -e OPTUNA_TRIALS=3 trainer python create_train_model.py

# Lancer le worker Prefect (réentraînement automatique)
docker-compose run --rm prefect-server python flow.py

# Accès aux interfaces
# Frontend  → http://localhost:8501
# Backend   → http://localhost:8000/health
# MLflow    → http://localhost:5000
# Prefect   → http://localhost:4200
```
