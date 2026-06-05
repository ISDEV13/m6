import io
import os
import sqlite3
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from PIL import Image

app = FastAPI()

MODEL_PATH = os.getenv("MODEL_PATH", "outputs/model/cnn_mnist.keras")

model = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
active_model_name = os.path.basename(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@app.get("/models")
def list_models():
    """Retourne la liste des modèles disponibles triés du plus récent au plus ancien."""
    model_dir = os.path.dirname(MODEL_PATH)
    if not os.path.exists(model_dir):
        return {"models": []}
    files = [f for f in os.listdir(model_dir) if f.endswith(".keras")]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(model_dir, f)), reverse=True)
    return {"models": files}


@app.post("/models/select")
def select_model(filename: str):
    """Charge le modèle demandé en mémoire."""
    global model, active_model_name
    model_dir = os.path.dirname(MODEL_PATH)
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"{filename} introuvable.")
    model = tf.keras.models.load_model(path)
    active_model_name = filename
    return {"status": "ok", "model": filename}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Modele non trouve.")
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L").resize((28, 28))
    arr = np.array(img, dtype="float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)

    proba = model.predict(arr, verbose=0)[0]
    prediction = int(np.argmax(proba))
    confidence = float(proba[prediction])

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "probabilities": {str(i): round(float(p), 4) for i, p in enumerate(proba)},
        "model": active_model_name,
    }


CORRECTIONS_DIR = "outputs/corrections"
DB_PATH = "outputs/corrections.db"


def get_db():
    os.makedirs("outputs", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS corrections "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, label INTEGER, retrained INTEGER DEFAULT 0)"
    )
    # Migration : ajoute la colonne si la table existait sans elle
    try:
        conn.execute("ALTER TABLE corrections ADD COLUMN retrained INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # La colonne existe déjà
    conn.commit()
    return conn


@app.post("/correct")
async def correct(file: UploadFile = File(...), label: int = Form(...)):
    if not 0 <= label <= 9:
        raise HTTPException(status_code=422, detail="Label doit être entre 0 et 9.")

    os.makedirs(CORRECTIONS_DIR, exist_ok=True)

    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L").resize((28, 28))

    conn = get_db()
    count = conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]
    img_name = f"{count:05d}_label{label}.png"
    img_path = os.path.join(CORRECTIONS_DIR, img_name)
    img.save(img_path)

    conn.execute("INSERT INTO corrections (path, label) VALUES (?, ?)", (img_path, label))
    conn.commit()
    conn.close()

    return {"status": "ok", "path": img_path, "label": label}
