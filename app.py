from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Reconocimiento de rostros — Lab 03",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
RESULTADOS_DIR = BASE_DIR / "resultados"
EVIDENCIA_DIR = RESULTADOS_DIR / "evidencia"

DATASETS: dict[str, dict[str, Any]] = {
    "Olivetti": {
        "slug": "olivetti",
        "split_desc": "Conjunto de prueba (25 %): 100 imágenes | Identidades: 40 | No participa del ajuste.",
        "shape": (64, 64),
    },
    "LFW": {
        "slug": "lfw",
        "split_desc": "Conjunto de prueba (25 %): 694 imágenes | Identidades: 50 | No participa del ajuste.",
        "shape": (62, 47),
    },
}

EMBEDDINGS: dict[str, str] = {
    "PCA": "PCA",
    "LDA": "LDA",
    "Fisherfaces": "Fisherfaces",
}

ENSAMBLES: dict[str, str] = {
    "Random Forest": "RF",
    "AdaBoost": "ADA",
    "Gradient Boosting": "GB",
}

BUSQUEDAS: dict[str, str] = {
    "Grid": "Grid",
    "Random": "Random",
}

MODELOS_OMITIDOS_GITHUB: dict[tuple[str, str, str, str], str] = {
    ("lfw", "Fisherfaces", "RF", "Grid"): "Fisherfaces_RF_Grid.joblib (112.16 MB)",
    ("lfw", "Fisherfaces", "RF", "Random"): "Fisherfaces_RF_Random.joblib (112.16 MB)",
    ("lfw", "PCA", "RF", "Grid"): "PCA_RF_Grid.joblib (143.71 MB)",
    ("lfw", "PCA", "RF", "Random"): "PCA_RF_Random.joblib (143.71 MB)",
}


@st.cache_data(show_spinner=False)
def cargar_csv_evidencia(nombre: str) -> pd.DataFrame | None:
    ruta = EVIDENCIA_DIR / nombre
    if not ruta.exists():
        return None
    return pd.read_csv(ruta)


@st.cache_data(show_spinner=False)
def cargar_metadatos() -> dict[str, Any] | None:
    ruta = EVIDENCIA_DIR / "metadatos_evidencia.json"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def cargar_splits(slug: str) -> dict[str, Any] | None:
    ruta = RESULTADOS_DIR / slug / "splits.joblib"
    if not ruta.exists():
        return None
    return joblib.load(ruta)


@st.cache_resource(show_spinner=False)
def cargar_modelo(ruta_str: str) -> Any:
    return joblib.load(Path(ruta_str))


def extraer_datos_test(splits: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if isinstance(splits, dict):
        X_te = np.asarray(splits.get("X_te", splits.get("X_test", [])))
        y_te = np.asarray(splits.get("y_te", splits.get("y_test", [])))
        raw_names = splits.get("target_names", splits.get("names", None))
    else:
        X_te = np.asarray(getattr(splits, "X_te", getattr(splits, "X_test", [])))
        y_te = np.asarray(getattr(splits, "y_te", getattr(splits, "y_test", [])))
        raw_names = getattr(splits, "target_names", None)

    if len(y_te) == 0:
        return X_te, y_te, []

    if raw_names is not None and len(raw_names) > int(np.max(y_te)):
        labels = [f"#{i:03d} — {raw_names[int(y)]}" for i, y in enumerate(y_te)]
    else:
        labels = [f"#{i:03d} — Persona {int(y)}" for i, y in enumerate(y_te)]

    if X_te.ndim == 3:
        X_te = X_te.reshape(len(X_te), -1)

    return X_te, y_te, labels


def inferir_shape(vector: np.ndarray, default_shape: tuple[int, int]) -> tuple[int, int]:
    n_pix = vector.size
    h, w = default_shape
    if h * w == n_pix:
        return default_shape
    lado = int(round(np.sqrt(n_pix)))
    if lado * lado == n_pix:
        return (lado, lado)
    return default_shape


def mostrar_aviso_modelo_faltante(
    slug: str,
    emb_code: str,
    ens_code: str,
    bus_code: str,
    ruta: Path,
) -> None:
    clave = (slug.lower(), emb_code, ens_code, bus_code)
    if clave in MODELOS_OMITIDOS_GITHUB:
        st.warning(
            f"El artefacto **{MODELOS_OMITIDOS_GITHUB[clave]}** se omitió del repositorio "
            "remoto por superar el límite de 100 MB de GitHub. Se conserva íntegro en el "
            "paquete `.zip` de entrega y en `C:\\Users\\carlo\\respaldo_joblib_lfw\\` "
            "para ejecución local con el entorno `lab02-ml-2026-2`."
        )
    else:
        st.warning(
            f"No se encontró el pipeline entrenado en `{ruta}`. Verifica que los "
            "artefactos de `resultados/` estén presentes en el despliegue."
        )

    df_res = cargar_csv_evidencia("resumen_36_busquedas.csv")
    if df_res is not None and not df_res.empty:
        st.subheader("Evidencia registrada para este experimento")
        filtrado = df_res.copy()
        for col, val in [
            ("dataset", slug),
            ("embedding", emb_code),
            ("ensamble", ens_code),
            ("busqueda", bus_code),
        ]:
            if col in filtrado.columns:
                sub = filtrado[filtrado[col].astype(str).str.lower() == val.lower()]
                if not sub.empty:
                    filtrado = sub
        st.dataframe(filtrado, use_container_width=True)


def render_rostro(vector: np.ndarray, shape: tuple[int, int], titulo: str) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    img = vector.reshape(inferir_shape(vector, shape))
    ax.imshow(img, cmap="gray")
    ax.set_title(titulo, fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def main() -> None:
    st.sidebar.header("Configuración")

    dataset_label = st.sidebar.selectbox("Dataset", list(DATASETS.keys()))
    ds_cfg = DATASETS[dataset_label]
    slug = ds_cfg["slug"]

    emb_label = st.sidebar.radio("Representación", list(EMBEDDINGS.keys()))
    ens_label = st.sidebar.radio("Ensamble", list(ENSAMBLES.keys()))
    bus_label = st.sidebar.radio("Estrategia de búsqueda", list(BUSQUEDAS.keys()))

    emb_code = EMBEDDINGS[emb_label]
    ens_code = ENSAMBLES[ens_label]
    bus_code = BUSQUEDAS[bus_label]

    splits = cargar_splits(slug)
    if splits is None:
        st.title("Reconocimiento de rostros — Lab 03 (Embeddings y Ensambles)")
        st.warning(f"No se encontró `resultados/{slug}/splits.joblib`.")
        st.stop()

    X_test, y_test, labels = extraer_datos_test(splits)
    if len(labels) == 0:
        st.title("Reconocimiento de rostros — Lab 03 (Embeddings y Ensambles)")
        st.warning("El archivo `splits.joblib` no contiene muestras de prueba válidas.")
        st.stop()

    idx = st.sidebar.selectbox(
        "Fotografía de TEST",
        options=list(range(len(labels))),
        format_func=lambda i: labels[i],
    )

    n_id = splits.get("n_identidades") if isinstance(splits, dict) else None
    extra_info = f" | Identidades: {n_id}" if n_id is not None else ""

    st.title("Reconocimiento de rostros — Lab 03 (Embeddings y Ensambles)")
    st.caption(f"Dataset: **{dataset_label}**{extra_info} | {ds_cfg['split_desc']}")

    ruta_modelo = RESULTADOS_DIR / slug / f"{emb_code}_{ens_code}_{bus_code}.joblib"
    if not ruta_modelo.exists():
        mostrar_aviso_modelo_faltante(slug, emb_code, ens_code, bus_code, ruta_modelo)
        st.stop()

    try:
        modelo = cargar_modelo(str(ruta_modelo))
    except Exception as exc:
        st.warning(
            f"No fue posible deserializar `{ruta_modelo.name}` en este contenedor "
            f"({type(exc).__name__}). Revisa el respaldo local en `lab02-ml-2026-2`."
        )
        st.stop()

    muestra = X_test[idx : idx + 1]
    real_id = int(y_test[idx])
    pred_id = int(modelo.predict(muestra)[0])

    col1, col2 = st.columns([1, 2])
    with col1:
        render_rostro(X_test[idx], ds_cfg["shape"], f"TEST #{idx:03d}")

    with col2:
        st.subheader("Resultado de inferencia")
        st.metric("Identidad real", f"Persona {real_id}")
        st.metric("Identidad predicha", f"Persona {pred_id}")
        if pred_id == real_id:
            st.success("Clasificación correcta en TEST.")
        else:
            st.info("Error de clasificación en TEST (útil para análisis por identidad).")

        if hasattr(modelo, "predict_proba"):
            probs = modelo.predict_proba(muestra)[0]
            top_idx = np.argsort(probs)[::-1][:5]
            df_probs = pd.DataFrame(
                {
                    "Identidad": [f"Persona {int(c)}" for c in modelo.classes_[top_idx]],
                    "Probabilidad": [float(probs[i]) for i in top_idx],
                }
            )
            st.dataframe(df_probs, use_container_width=True, hide_index=True)

    with st.expander("Resumen consolidado (36 búsquedas)"):
        df_res = cargar_csv_evidencia("resumen_36_busquedas.csv")
        if df_res is not None:
            st.dataframe(df_res, use_container_width=True)
        meta = cargar_metadatos()
        if meta is not None:
            st.json(meta)


if __name__ == "__main__":
    main()