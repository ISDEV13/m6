import io
import os

import numpy as np
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")

for key, default in [("prediction", None), ("confidence", None), ("img_bytes", None), ("probabilities", None), ("model_used", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

st.set_page_config(page_title="MNIST", layout="centered")
st.title("Reconnaissance de chiffres MNIST")

with st.sidebar:
    st.header("Modèle actif")
    try:
        r = requests.get(f"{BACKEND_URL}/models", timeout=5)
        models = r.json().get("models", [])
        if models:
            selected = st.selectbox("Choisir un modèle", options=models)
            if st.button("Charger ce modèle", use_container_width=True):
                r = requests.post(f"{BACKEND_URL}/models/select", params={"filename": selected}, timeout=10)
                if r.ok:
                    st.success(f"Modèle chargé : {selected}")
                else:
                    st.error("Erreur lors du chargement.")
        else:
            st.info("Aucun modèle disponible.")
    except Exception:
        st.warning("Backend inaccessible.")

st.write("Dessinez un chiffre (0-9) puis cliquez sur Prédire.")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=20,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Prédire", use_container_width=True):
    if canvas_result.image_data is None or canvas_result.image_data[:, :, :3].sum() == 0:
        st.warning("Veuillez dessiner quelque chose.")
    else:
        img = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")
        img = img.convert("L").resize((28, 28))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        try:
            r = requests.post(
                f"{BACKEND_URL}/predict",
                files={"file": ("canvas.png", img_bytes, "image/png")},
                timeout=10,
            )
            r.raise_for_status()
            result = r.json()
            st.session_state.prediction = result["prediction"]
            st.session_state.confidence = result["confidence"]
            st.session_state.img_bytes = img_bytes
            st.session_state.probabilities = result["probabilities"]
            st.session_state.model_used = result.get("model", "inconnu")
        except requests.exceptions.ConnectionError:
            st.error("Impossible de joindre le backend.")
        except Exception as e:
            st.error(f"Erreur : {e}")

if st.session_state.prediction is not None:
    pred = st.session_state.prediction
    probs = st.session_state.probabilities

    st.success(f"Prédiction : **{pred}**")
    st.caption(f"Modèle utilisé : `{st.session_state.model_used}`")
    st.bar_chart(
        data={str(i): float(probs[str(i)]) for i in range(10)},
        x_label="Chiffre",
        y_label="Probabilité",
        color="#4CAF50",
    )

    st.divider()
    st.subheader("Corriger la prédiction")
    corrected = st.selectbox("Quel est le bon chiffre ?", options=list(range(10)), index=pred)

    if st.button("Envoyer la correction", use_container_width=True):
        try:
            r = requests.post(
                f"{BACKEND_URL}/correct",
                files={"file": ("canvas.png", st.session_state.img_bytes, "image/png")},
                data={"label": corrected},
                timeout=10,
            )
            r.raise_for_status()
            st.success(f"Correction envoyée : {pred} → {corrected}")
        except Exception as e:
            st.error(f"Erreur : {e}")
