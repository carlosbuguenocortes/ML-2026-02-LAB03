# ML-2026-02-LAB03 — Embeddings Faciales Lineales, Ensambles y Búsqueda de Hiperparámetros

Extensión del pipeline académico de reconocimiento facial (**Laboratorio 02 → Laboratorio 03**) sobre **Olivetti** y **LFW**, incorporando **PCA** (*Eigenfaces*), **LDA** y **Fisherfaces** junto con clasificadores de ensamble (**Random Forest**, **AdaBoost** y **Gradient Boosting**) y optimización mediante **GridSearchCV** y **RandomizedSearchCV** bajo protocolo sin fuga de datos.

La pregunta de trabajo es si una fotografía nueva corresponde a una identidad ya conocida. El píxel no se compara directo: primero se obtiene un embedding lineal y después un clasificador elige la identidad.

- **Autores:** Constantino Bekios y Carlos Bugueño (UCN, Coquimbo)
- **Repositorio:** [https://github.com/carlosbuguenocortes/ML-2026-02-LAB03](https://github.com/carlosbuguenocortes/ML-2026-02-LAB03)
- **Demo interactiva (Streamlit Cloud):** [https://ml-2026-02-lab03-carlos.streamlit.app/](https://ml-2026-02-lab03-carlos.streamlit.app/)

## Requisitos y entornos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda) para reproducción científica local.
- Uso académico de **Olivetti** y **LFW**, con atribución a `scikit-learn` y a las fuentes originales de las fotografías.
- **Entorno local oficial (`environment.yml`):** nombre **`lab02-ml-2026-2`** (Python `3.11.18`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `joblib==1.6.0`).
- **Despliegue web (Streamlit Cloud):** usa `requirements.txt` y `runtime.txt` (`3.11`) para instalación rápida en Linux y carga artefactos preentrenados sin reajustar.

~~~bash
conda env create -f environment.yml
conda activate lab02-ml-2026-2
~~~

Para recrearlo:

~~~bash
conda env update -f environment.yml --prune
~~~

Los valores por defecto (semilla `42`, `25 %` de prueba, caché en `data/cache`) alcanzan para ejecutar el laboratorio. Si quiere cambiarlos:

~~~bash
cp .env.example .env
~~~

## Cómo ejecutar

### Laboratorio 03 (36 búsquedas, evidencia consolidada y app)

Desde la raíz del repositorio, con `lab02-ml-2026-2` activado:

~~~bash
python -u run_olivetti_lab03.py      # 18 búsquedas Olivetti + splits/modelos
python -u run_lfw_lab03.py           # 18 búsquedas LFW + splits/modelos
python -u generar_evidencia_lab03.py # Consolida 36 filas, Δ Grid vs. Random y JSON
streamlit run app.py                 # Interfaz web local sobre TEST sin reajuste
~~~

### Comandos base heredados (exploración y compatibilidad)

~~~bash
python main.py olivetti       # PCA y LDA; guarda tabla, figuras y modelos
python main.py lfw            # Protocolo LFW (hasta 50 identidades, mín. 20 fotos/clase)
python main.py experimentos   # Ejecución conjunta de referencia
~~~

La primera ejecución descarga Olivetti en `data/cache/`. **TRAIN** aprende la media, las direcciones y el clasificador; **TEST** solo pasa por `transform` y `predict`.

Salidas esperadas:
- **Olivetti:** `X (400, 4096)`, `train (300, 4096)`, `test (100, 4096)`, `40` identidades (`64×64`).
- **LFW:** `2.773` imágenes (`62×47`, `resize=0.5`), `50` identidades; `TRAIN` (`2.079`) y `TEST` (`694`).
- **Splits serializados:** `resultados/<dataset>/splits.joblib` con claves `X_tr`, `X_te`, `y_tr`, `y_te` y `n_identidades`.

## Estado de módulos

| Módulo | Estado | Qué hace |
| --- | --- | --- |
| `src/datos/olivetti.py` | Listo | 400 fotos, 40 identidades, 64×64 |
| `src/datos/division.py` | Listo | Split estratificado, índices disjuntos |
| `src/embeddings/pca.py` | Listo | PCA ajustado solo con TRAIN; eigenfaces y varianza |
| `src/embeddings/lda.py` | Listo | LDA con `solver="svd"`; `d ≤ C−1` |
| `src/embeddings/fisherfaces.py` | Implementado | PCA y después LDA, ambos ajustados en TRAIN |
| `src/datos/lfw.py` | Implementado | Hasta 50 identidades con al menos 20 fotos |
| `src/clasificadores/` | Listo | Ensambles (`RF`, `ADA`, `GB`) y clasificadores base (`SVM`, `k-NN`, árbol) |
| `src/evaluacion/` | Listo | Accuracy, macro-F1, confusión, curva PCA, t-SNE y UMAP |
| `src/interfaz/` y `app.py` | Listo | Foto de prueba, acierto, top-5 de probabilidades y evidencia |

## Protocolo experimental

- Semilla `42` y `test_size=0.25`, con `stratify=y` (sin fuga de datos).
- **Matriz Lab 03:** `3` embeddings (`PCA`, `LDA`, `Fisherfaces`) × `3` ensambles (`RF`, `ADA`, `GB`) × `2` estrategias (`GridSearchCV` con 12 candidatos y `RandomizedSearchCV` con 6 candidatos) = **36 búsquedas**.
- **Validación:** `StratifiedKFold(n_splits=3)`, `scoring="f1_macro"`, `refit="f1_macro"`, `error_score="raise"` y `n_jobs=1` para estabilidad en equipos con 8 GB de RAM.
- **Dimensiones y clasificadores base (Lab 02):** `d = 10, 20, 30` (LDA acotada a `C − 1`); SVM lineal (`C=1.0`, `probability=True`, silenciando solo el aviso de deprecación de `scikit-learn 1.9`), k-NN (`k=3`) y árbol (`max_depth=8`).
- **Mapas 2D:** t-SNE (`perplexity=30`) y UMAP (`n_neighbors=15`, `min_dist=0.1`, `random_state=42`) sobre `Z_train` con `d=20` (complementarios a `accuracy` y `macro-F1`).

Salidas y evidencia:
- `resultados/evidencia/resumen_36_busquedas.csv`, `comparacion_grid_vs_random.csv` y `metadatos_evidencia.json`.
- `data/resultados/resultados_modelos.csv`, `figuras/` y `data/modelos/` (regenerables).

## Gestión de artefactos y límite de GitHub

Por el límite de **100 MB por archivo** de GitHub, cuatro modelos `RF` de LFW se omitieron del repositorio remoto:

- `resultados/lfw/PCA_RF_Grid.joblib` (143.71 MB)
- `resultados/lfw/PCA_RF_Random.joblib` (143.71 MB)
- `resultados/lfw/Fisherfaces_RF_Grid.joblib` (112.16 MB)
- `resultados/lfw/Fisherfaces_RF_Random.joblib` (112.16 MB)

En Streamlit Cloud, `app.py` muestra un aviso informativo y la evidencia registrada en `resumen_36_busquedas.csv` para esas cuatro combinaciones. Los **36 experimentos y artefactos completos** se conservan en el paquete `.zip` de entrega y en el respaldo local (`C:\Users\carlo\respaldo_joblib_lfw\`).

## Interfaz

`streamlit run app.py` permite elegir `dataset`, `representación`, `ensamble`, `estrategia de búsqueda` y muestra de `TEST`, mostrando identidad real, predicción, probabilidad y el resumen consolidado.

No cargue fotografías personales: los rostros son datos biométricos.

## Presentación

La presentación de la sesión está en `docs/lab-embeddings-faciales.tex` (tema Auriga; copia local, excluida de GitHub).

~~~bash
cd docs
pdflatex lab-embeddings-faciales.tex
pdflatex lab-embeddings-faciales.tex
~~~

## Diseño en breve

`PipelineExperimentos` coordina:

1. `CargadorOlivetti` o `CargadorLFW`.
2. `DivisorEstratificado`, manteniendo identidades compartidas entre `TRAIN` y `TEST`.
3. `FabricaExtractores`: PCA, LDA y Fisherfaces.
4. `FabricaClasificadores` y `Evaluador` sobre el embedding, sin ajustar sobre `TEST`.
5. `Visualizador` para curva de varianza, eigenfaces, confusiones y mapas.
6. `ServicioReconocimiento`, leyendo los artefactos serializados sin reajustar.

## Ética

- El análisis es académico y no justifica vigilancia ni un rendimiento en poblaciones nuevas.
- Use Olivetti y LFW respetando sus condiciones y cite las fuentes.
- No incorpore fotografías personales sin autorización ni infiera atributos sensibles.
- Un acierto en este conjunto de prueba no demuestra que el sistema reconozca a otras personas.

## Estructura del repositorio

~~~text
main.py                    Experimentos base, tabla y figuras
app.py                     Interfaz Streamlit (local y nube)
run_olivetti_lab03.py      18 búsquedas y artefactos de Olivetti
run_lfw_lab03.py           18 búsquedas y artefactos de LFW
generar_evidencia_lab03.py Consolidación de 36 filas, Δ y JSON
environment.yml            Entorno Conda oficial (lab02-ml-2026-2)
requirements.txt           Dependencias para Streamlit Cloud
runtime.txt                Versión de Python para despliegue (3.11)
src/pipeline.py            PipelineExperimentos
src/datos/                 Olivetti y LFW
src/embeddings/            PCA, LDA y Fisherfaces
src/clasificadores/        Ensambles y clasificadores base
src/evaluacion/            Métricas y figuras
src/interfaz/              Predicción sobre el conjunto de prueba
resultados/                splits.joblib, pipelines .joblib y evidencia/
data/                      Caché, modelos y CSV (generados)
figuras/                   Curva, eigenfaces, mapas y confusiones
docs/                      Presentación Beamer (solo copia local)
~~~