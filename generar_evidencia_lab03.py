from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "resultados" / "evidencia"
OUT_DIR.mkdir(parents=True, exist_ok=True)

tablas = []
for ds in ["olivetti", "lfw"]:
    df = pd.read_csv(BASE_DIR / "resultados" / ds / "resumen_busquedas.csv").copy()
    df["dataset"] = ds.upper()
    df["n_candidatos"] = np.where(df["busqueda"] == "Grid", 12, 6)
    tablas.append(df)

consolidado = pd.concat(tablas, ignore_index=True)
consolidado.to_csv(OUT_DIR / "resumen_36_busquedas.csv", index=False)

# Comparación Grid vs Random por dataset, embedding y algoritmo
filas_comp = []
for ds in ["olivetti", "lfw"]:
    df = pd.read_csv(BASE_DIR / "resultados" / ds / "resumen_busquedas.csv")
    piv_f1 = df.pivot_table(index=["embedding", "algoritmo"], columns="busqueda", values="f1_test")
    piv_cv = df.pivot_table(index=["embedding", "algoritmo"], columns="busqueda", values="f1_cv")
    piv_t = df.pivot_table(index=["embedding", "algoritmo"], columns="busqueda", values="tiempo_busqueda_s")

    for (emb, alg) in piv_f1.index:
        filas_comp.append({
            "dataset": ds.upper(),
            "embedding": emb,
            "algoritmo": alg,
            "f1_cv_grid": piv_cv.loc[(emb, alg), "Grid"],
            "f1_cv_random": piv_cv.loc[(emb, alg), "Random"],
            "diff_f1_cv_grid_minus_random": piv_cv.loc[(emb, alg), "Grid"] - piv_cv.loc[(emb, alg), "Random"],
            "f1_test_grid": piv_f1.loc[(emb, alg), "Grid"],
            "f1_test_random": piv_f1.loc[(emb, alg), "Random"],
            "diff_f1_test_grid_minus_random": piv_f1.loc[(emb, alg), "Grid"] - piv_f1.loc[(emb, alg), "Random"],
            "tiempo_grid_s": piv_t.loc[(emb, alg), "Grid"],
            "tiempo_random_s": piv_t.loc[(emb, alg), "Random"],
            "ahorro_s_random_vs_grid": piv_t.loc[(emb, alg), "Grid"] - piv_t.loc[(emb, alg), "Random"],
            "ratio_tiempo_grid_over_random": piv_t.loc[(emb, alg), "Grid"] / max(piv_t.loc[(emb, alg), "Random"], 1e-9),
        })

comp_df = pd.DataFrame(filas_comp)
comp_df.to_csv(OUT_DIR / "comparacion_grid_vs_random.csv", index=False)

# Errores por identidad en el mejor modelo de cada dataset
errores = {}
for ds in ["olivetti", "lfw"]:
    df = pd.read_csv(BASE_DIR / "resultados" / ds / "resumen_busquedas.csv")
    best = df.sort_values(["f1_test", "f1_cv"], ascending=False).iloc[0]
    cm_path = BASE_DIR / "resultados" / ds / f"{best['embedding']}_{best['algoritmo']}_{best['busqueda']}_confusion.csv"
    cm = pd.read_csv(cm_path).values
    soporte = cm.sum(axis=1)
    aciertos = np.diag(cm)
    tasa_error = np.where(soporte > 0, 1.0 - (aciertos / np.maximum(soporte, 1)), 0.0)
    idx_orden = np.argsort(tasa_error)[::-1]
    errores[ds] = {
        "mejor_modelo": f"{best['embedding']}_{best['algoritmo']}_{best['busqueda']}",
        "f1_test": float(best["f1_test"]),
        "accuracy_test": float(best["accuracy_test"]),
        "peores_identidades": [
            {
                "id": int(i),
                "soporte_test": int(soporte[i]),
                "aciertos": int(aciertos[i]),
                "tasa_error": round(float(tasa_error[i]), 4),
            }
            for i in idx_orden[:10]
        ],
    }

meta = {
    "python": sys.version.split()[0],
    "sklearn": sklearn.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "platform": platform.platform(),
    "processor": platform.processor(),
    "n_jobs_protocolo": 1,
    "random_state": 42,
    "errores_por_identidad": errores,
}
(OUT_DIR / "metadatos_evidencia.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

print("Generado en:", OUT_DIR)
print(comp_df.groupby("dataset")[["diff_f1_cv_grid_minus_random", "diff_f1_test_grid_minus_random", "ahorro_s_random_vs_grid"]].mean().round(4).to_string())