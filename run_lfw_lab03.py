from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

OUT_DIR = Path("resultados/lfw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

lfw = fetch_lfw_people(resize=0.5, min_faces_per_person=20)
X, y_raw = lfw.data, lfw.target

# Seleccionar hasta 50 identidades de mayor frecuencia y reindexar IDs
counts = np.bincount(y_raw)
top_ids = np.argsort(counts)[::-1][:50]
mask = np.isin(y_raw, top_ids)
X = X[mask]
y_sel = y_raw[mask]
mapa = {old: new for new, old in enumerate(sorted(top_ids))}
y = np.array([mapa[val] for val in y_sel])

n_identidades = len(np.unique(y))
print(f"LFW seleccionado: {X.shape[0]} fotos, {n_identidades} identidades")

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

joblib.dump(
    {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "n_identidades": n_identidades,
    },
    OUT_DIR / "splits.joblib",
)

d = min(20, len(set(y_tr)) - 1)


def representaciones():
    return {
        "PCA": PCA(n_components=20, svd_solver="full"),
        "LDA": LDA(n_components=d, solver="svd"),
        "Fisherfaces": Pipeline([
            ("pca", PCA(n_components=100, svd_solver="full")),
            ("lda", LDA(n_components=d, solver="svd")),
        ]),
    }


modelos = {
    "RF": RandomForestClassifier(
        bootstrap=True, max_features="sqrt", n_jobs=1, random_state=42
    ),
    "ADA": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(random_state=42), random_state=42
    ),
    "GB": GradientBoostingClassifier(loss="log_loss", random_state=42),
}

p = "clasificador__"
espacios = {
    "RF": {
        p + "n_estimators": [100, 200],
        p + "max_depth": [10, 20, None],
        p + "min_samples_leaf": [1, 2],
    },
    "ADA": {
        p + "n_estimators": [100, 200],
        p + "learning_rate": [0.05, 0.1, 1.0],
        p + "estimator__max_depth": [1, 2],
    },
    "GB": {
        p + "n_estimators": [50, 100],
        p + "learning_rate": [0.05, 0.1],
        p + "max_depth": [1, 2, 3],
    },
}

cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(X_tr, y_tr))
comun = dict(
    cv=cv,
    scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
    refit="f1_macro",
    n_jobs=1,
    return_train_score=True,
    error_score="raise",
)

ganadores = []
for rep, emb in representaciones().items():
    for alg, clf in modelos.items():
        pipe = Pipeline([("embedding", clone(emb)), ("clasificador", clone(clf))])
        for nombre in ["Grid", "Random"]:
            print(f"Ejecutando LFW: {rep} | {alg} | {nombre} ...")
            bus = (
                GridSearchCV(clone(pipe), espacios[alg], **comun)
                if nombre == "Grid"
                else RandomizedSearchCV(
                    clone(pipe), espacios[alg], n_iter=6, random_state=42, **comun
                )
            )
            t0 = perf_counter()
            bus.fit(X_tr, y_tr)
            segundos = perf_counter() - t0
            ganadores.append((rep, alg, nombre, bus, segundos))

            pd.DataFrame(bus.cv_results_).to_csv(
                OUT_DIR / f"{rep}_{alg}_{nombre}_cv.csv", index=False
            )

resumen = []
for rep, alg, nombre, bus, segundos in ganadores:
    t0 = perf_counter()
    pred = bus.predict(X_te)
    t_pred = perf_counter() - t0

    resumen.append(dict(
        dataset="LFW",
        n_identidades=n_identidades,
        embedding=rep,
        algoritmo=alg,
        busqueda=nombre,
        mejores_parametros=bus.best_params_,
        f1_cv=bus.best_score_,
        de_cv=bus.cv_results_["std_test_f1_macro"][bus.best_index_],
        tiempo_busqueda_s=segundos,
        tiempo_prediccion_s=t_pred,
        accuracy_test=accuracy_score(y_te, pred),
        f1_test=f1_score(y_te, pred, average="macro"),
    ))
    joblib.dump(bus.best_estimator_, OUT_DIR / f"{rep}_{alg}_{nombre}.joblib")
    pd.DataFrame(confusion_matrix(y_te, pred)).to_csv(
        OUT_DIR / f"{rep}_{alg}_{nombre}_confusion.csv", index=False
    )

pd.DataFrame(resumen).to_csv(OUT_DIR / "resumen_busquedas.csv", index=False)
print("Listo. Resultados guardados en", OUT_DIR)