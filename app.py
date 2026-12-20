#!/usr/bin/env python3
"""Interfaz web para revisar rostros de prueba con pipelines de Lab 03 ya ajustados.

Uso (con el entorno conda activado):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="Lab 03 — Ensambles y embeddings", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
RESULTADOS_DIR = BASE_DIR / "resultados"

EMBEDDINGS = {
    "PCA": "PCA",
    "LDA": "LDA",
    "Fisherfaces": "Fisherfaces",
}
ENSAMBLES = {
    "RF": "Random Forest",
    "ADA": "AdaBoost",
    "GB": "Gradient Boosting",
}
BUSQUEDAS = ["Grid", "Random"]


@st.cache_resource
def cargar_dataset(dataset: str) -> dict:
    if dataset == "Olivetti":
        data = fetch_olivetti_faces(shuffle=True, random_state=42)
        X, y = data.data, data.target
        shape_img = data.images.shape[1:]
        nombres = [f"Persona {i:02d}" for i in range(len(np.unique(y)))]
    elif dataset == "LFW":
        data = fetch_lfw_people(resize=0.5, min_faces_per_person=20)
        X_raw, y_raw = data.data, data.target
        counts = np.bincount(y_raw)
        top_ids = np.argsort(counts)[::-1][:50]
        mask = np.isin(y_raw, top_ids)
        X = X_raw[mask]
        y_sel = y_raw[mask]
        orden_ids = sorted(top_ids)
        mapa = {old: new for new, old in enumerate(orden_ids)}
        y = np.array([mapa[val] for val in y_sel])
        shape_img = data.images.shape[1:]
        nombres = [f"{data.target_names[old]} (ID {new})" for new, old in enumerate(orden_ids)]
    else:
        raise ValueError(f"Dataset no soportado: {dataset}")

    split_path = RESULTADOS_DIR / dataset.lower() / "splits.joblib"
    if split_path.exists():
        saved = joblib.load(split_path)
        X_tr, X_te = saved["X_tr"], saved["X_te"]
        y_tr, y_te = saved["y_tr"], saved["y_te"]
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

    return {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "shape_img": shape_img,
        "nombres": nombres,
    }


@st.cache_resource
def cargar_modelo(dataset: str, embedding: str, algoritmo: str, busqueda: str):
    ruta = RESULTADOS_DIR / dataset.lower() / f"{embedding}_{algoritmo}_{busqueda}.joblib"
    if not ruta.exists():
        return None, ruta
    return joblib.load(ruta), ruta


def obtener_probabilidades(modelo, X_muestra: np.ndarray, n_clases: int) -> tuple[np.ndarray, str]:
    classes = getattr(modelo, "classes_", None)
    probs = np.zeros(n_clases, dtype=float)

    if hasattr(modelo, "predict_proba"):
        raw = modelo.predict_proba(X_muestra)[0]
        if classes is not None:
            for c, p in zip(classes, raw):
                probs[int(c)] = float(p)
        else:
            probs[: len(raw)] = raw
        return probs, "Probabilidades estimadas por el pipeline entrenado (sin reajustar)."

    if hasattr(modelo, "decision_function"):
        scores = np.asarray(modelo.decision_function(X_muestra)[0], dtype=float)
        exp_s = np.exp(scores - np.max(scores))
        norm = exp_s / np.sum(exp_s)
        if classes is not None:
            for c, p in zip(classes, norm):
                probs[int(c)] = float(p)
        else:
            probs[: len(norm)] = norm
        return probs, "Puntuaciones normalizadas vía softmax (sin reajustar)."

    pred = int(modelo.predict(X_muestra)[0])
    probs[pred] = 1.0
    return probs, "Predicción puntual (el estimador no expone probabilidades)."


def main() -> None:
    st.title("Reconocimiento de rostros — Lab 03 (Embeddings y Ensambles)")

    with st.sidebar:
        st.header("Configuración")
        dataset = st.selectbox("Dataset", options=["Olivetti", "LFW"])
        embedding = st.radio(
            "Representación",
            options=list(EMBEDDINGS.keys()),
            format_func=lambda k: EMBEDDINGS[k],
        )
        algoritmo = st.radio(
            "Ensamble",
            options=list(ENSAMBLES.keys()),
            format_func=lambda k: ENSAMBLES[k],
        )
        busqueda = st.radio("Estrategia de búsqueda", options=BUSQUEDAS)

        bundle = cargar_dataset(dataset)
        X_te, y_te = bundle["X_te"], bundle["y_te"]
        nombres = bundle["nombres"]

        etiquetas = [
            f"#{i:03d} — {nombres[int(y_te[i])] if int(y_te[i]) < len(nombres) else f'ID {int(y_te[i])}'}"
            for i in range(len(y_te))
        ]
        indice = st.selectbox("Fotografía de TEST", options=range(len(etiquetas)), format_func=lambda i: etiquetas[i])

    st.caption(
        f"Dataset: **{dataset}** | Conjunto de prueba (25 %): **{len(y_te)} imágenes** | "
        f"Identidades: **{len(np.unique(bundle['y_tr']))}** | No participa del ajuste."
    )

    modelo, ruta_modelo = cargar_modelo(dataset, embedding, algoritmo, busqueda)
    if modelo is None:
        st.error(f"No se encontró el pipeline entrenado en `{ruta_modelo}`.")
        st.stop()

    x_img = X_te[indice : indice + 1]
    y_real = int(y_te[indice])
    y_pred = int(modelo.predict(x_img)[0])
    probs, nota = obtener_probabilidades(modelo, x_img, len(nombres))
    acierto = y_real == y_pred

    nombre_real = nombres[y_real] if y_real < len(nombres) else f"ID {y_real}"
    nombre_pred = nombres[y_pred] if y_pred < len(nombres) else f"ID {y_pred}"

    col_foto, col_res = st.columns([1, 1.5], gap="large")
    with col_foto:
        img = X_te[indice].reshape(bundle["shape_img"])
        st.image(img, caption=f"Real: {nombre_real}", clamp=True, width=280)

    with col_res:
        if acierto:
            st.success("Acierto: el pipeline identificó correctamente el rostro.")
        else:
            st.error("Error: la identidad predicha no coincide con la real.")

        m1, m2, m3 = st.columns(3)
        m1.markdown(f"**Identidad real**\n\n{nombre_real}")
        m2.markdown(f"**Identidad predicha**\n\n{nombre_pred}")
        m3.markdown(f"**Confianza máxima**\n\n{probs[y_pred]:.1%}")
        st.caption(nota)

        df_probs = pd.DataFrame(
            {
                "identidad": [nombres[i] if i < len(nombres) else f"ID {i}" for i in range(len(probs))],
                "probabilidad": probs,
            }
        ).sort_values("probabilidad", ascending=False)

        st.subheader("Top 10 identidades por probabilidad")
        st.bar_chart(df_probs.head(10), x="identidad", y="probabilidad", horizontal=True, sort=False)

        with st.expander("Ver probabilidades de todas las clases"):
            st.dataframe(df_probs.reset_index(drop=True), use_container_width=True)


if __name__ == "__main__":
    main()