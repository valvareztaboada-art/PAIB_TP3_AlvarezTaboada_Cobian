"""Clasificación sano / glaucoma / RD por imagen con ML clásico (Act. 4).

Unidad de muestra: la imagen (= sujeto). 36 imágenes de desarrollo (12 por grupo) y
~100-180 descriptores: p ≫ n, así que todo lo que aprende de los datos va DENTRO de cada
fold de entrenamiento:

    Pipeline: imputación (mediana) -> StandardScaler -> SelectKBest(ANOVA F) -> clasificador

y los hiperparámetros (incluido k de la selección) se eligen con una CV interna de 3 folds
estratificada dentro de cada fold externo (CV anidada). La CV externa son los 5 folds
estratificados del split (config/splits.json); para ver cuánto depende el resultado de la
partición se repite con otras semillas.

Conjuntos de features:
    textura         sólo textura (no depende de la segmentación)
    vascular_gt     sólo vasculares, desde el gold standard
    vascular_pred   sólo vasculares, desde la máscara predicha fuera de fold
    completo_gt     textura + vasculares del gold standard
    completo_pred   textura + vasculares predichos (lo único disponible para una imagen nueva)
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tp3 import datos, rutas

CARPETA = rutas.RESULTADOS / "act4"
CONJUNTOS = ("textura", "vascular_gt", "vascular_pred", "completo_gt", "completo_pred")
MODELOS = ("dummy", "knn", "svm", "rf")
NOMBRES = {"dummy": "Dummy (clase más frecuente)", "knn": "k-NN", "svm": "SVM", "rf": "Random Forest"}
K_SELECCION = (5, 10, 20, "all")
GRILLAS = {
    "dummy": {},
    "knn": dict(modelo__n_neighbors=[1, 3, 5, 7, 9], modelo__weights=["uniform", "distance"]),
    "svm": [dict(modelo__kernel=["linear"], modelo__C=[0.01, 0.1, 1, 10]),
            dict(modelo__kernel=["rbf"], modelo__C=[0.1, 1, 10, 100], modelo__gamma=["scale", 0.01])],
    "rf": dict(modelo__max_depth=[None, 3], modelo__min_samples_leaf=[1, 3]),
}
N_ARBOLES = 300
SCORING = "balanced_accuracy"


# ------------------------------------------------------------------ datos

def leer_descriptores(carpeta=None):
    carpeta = carpeta or CARPETA
    tex = pd.read_csv(carpeta / "descriptores_textura.csv")
    vasc = pd.read_csv(carpeta / "descriptores_vasculares.csv")
    return tex, vasc


def matriz(conjunto, tex=None, vasc=None):
    """(X DataFrame indexado por imagen_id con las 45 imágenes, y Series de grupos, columnas meta)."""
    if tex is None or vasc is None:
        tex, vasc = leer_descriptores()
    meta = ["grupo", "conjunto", "fold"]
    t = tex.set_index("imagen_id")
    partes = []
    if conjunto in ("textura", "completo_gt", "completo_pred"):
        partes.append(t[[c for c in t.columns if c.startswith("tex_")]])
    if conjunto != "textura":
        version = conjunto.rsplit("_", 1)[1]
        v = vasc[vasc.version == version].set_index("imagen_id")
        partes.append(v[[c for c in v.columns if c.startswith("vasc_")]])
    X = pd.concat(partes, axis=1).loc[t.index]
    return X, t["grupo"], t[meta]


def folds_split(ids, s):
    """Índices (posiciones en `ids`) de validación de cada uno de los 5 folds del split."""
    pos = {i: k for k, i in enumerate(ids)}
    return [np.array([pos[i] for i in f]) for f in s["folds"]]


def folds_semilla(y, semilla, n=5):
    skf = StratifiedKFold(n, shuffle=True, random_state=semilla)
    return [val for _, val in skf.split(np.zeros(len(y)), y)]


# ------------------------------------------------------------------ modelos

def construir(familia):
    pasos = [("imputar", SimpleImputer(strategy="median")), ("escalado", StandardScaler()),
             ("seleccion", SelectKBest(f_classif))]
    if familia == "dummy":
        return Pipeline(pasos[:2] + [("modelo", DummyClassifier(strategy="most_frequent"))])
    clf = {"knn": KNeighborsClassifier(),
           "svm": SVC(probability=True, random_state=0),
           "rf": RandomForestClassifier(n_estimators=N_ARBOLES, random_state=0, n_jobs=1)}[familia]
    return Pipeline(pasos + [("modelo", clf)])


def grilla(familia, n_features):
    if familia == "dummy":
        return {}
    ks = [k for k in K_SELECCION if k == "all" or k < n_features]
    g = GRILLAS[familia]
    if isinstance(g, list):
        return [dict(d, seleccion__k=ks) for d in g]
    return dict(g, seleccion__k=ks)


def buscar(familia, X, y, semilla=0):
    """GridSearchCV con CV interna de 3 folds estratificada (o el modelo solo, para el Dummy)."""
    modelo = construir(familia)
    if familia == "dummy":
        return modelo.fit(X, y), None
    interna = StratifiedKFold(3, shuffle=True, random_state=semilla)
    gs = GridSearchCV(modelo, grilla(familia, X.shape[1]), cv=interna, scoring=SCORING, n_jobs=1, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_, gs


def columnas_elegidas(modelo, columnas):
    if "seleccion" not in modelo.named_steps:
        return list(columnas)
    return list(np.asarray(columnas)[modelo.named_steps["seleccion"].get_support()])


def cv_externa(familia, X, y, folds, semilla=0):
    """CV anidada: para cada fold externo busca hiperparámetros en los otros 4 y evalúa en él.

    Devuelve (por_fold: lista de dicts, predicciones: DataFrame por imagen con probabilidades).
    """
    X = X.astype(float)
    Xv_, yv_ = X.values, np.asarray(y)
    por_fold, preds = [], []
    for k, val in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(yv_)), val)
        t = time.time()
        modelo, gs = buscar(familia, Xv_[tr], yv_[tr], semilla)
        p_val = modelo.predict(Xv_[val])
        p_tr = modelo.predict(Xv_[tr])
        proba = modelo.predict_proba(Xv_[val])
        clases = list(modelo.classes_)
        por_fold.append(dict(
            fold=k, n_train=len(tr), n_val=len(val),
            accuracy_train=accuracy_score(yv_[tr], p_tr),
            accuracy=accuracy_score(yv_[val], p_val),
            accuracy_balanceada=balanced_accuracy_score(yv_[val], p_val),
            f1_macro=f1_score(yv_[val], p_val, average="macro", labels=datos.CLASES, zero_division=0),
            score_cv_interna=float(gs.best_score_) if gs is not None else np.nan,
            hiperparametros={k2: v for k2, v in (gs.best_params_.items() if gs is not None else [])},
            features_elegidas=columnas_elegidas(modelo, X.columns),
            segundos=time.time() - t))
        for j, idx in enumerate(val):
            preds.append(dict(imagen_id=X.index[idx], grupo=yv_[idx], prediccion=p_val[j], fold=k,
                              **{f"prob_{c}": float(proba[j, clases.index(c)]) for c in clases}))
    return por_fold, pd.DataFrame(preds)


# ------------------------------------------------------------------ importancia

def grupos_de_columnas(columnas, por="familia_roi"):
    """Agrupa columnas para la importancia por permutación conjunta: por familia y ROI."""
    from tp3.descriptores_imagen import familia

    grupos = {}
    for c in columnas:
        fam, medida, roi = familia(c)
        clave = {"familia_roi": f"{fam} · {roi}", "familia": fam, "roi": roi, "columna": c}[por]
        grupos.setdefault(clave, []).append(c)
    return grupos


def importancia_permutacion(familia, X, y, folds, grupos, n_repeticiones=30, semilla=0):
    """Caída de accuracy balanceada en validación al permutar (juntas) las columnas de cada grupo.

    Se reentrena el modelo de cada fold externo (con su búsqueda interna) y se permuta sólo en
    su fold de validación: mide qué usa el modelo para generalizar, no para memorizar.
    """
    X = X.astype(float)
    rng = np.random.default_rng(semilla)
    yv_ = np.asarray(y)
    caidas = {g: [] for g in grupos}
    for val in folds:
        tr = np.setdiff1d(np.arange(len(yv_)), val)
        modelo, _ = buscar(familia, X.values[tr], yv_[tr], semilla)
        Xval = X.iloc[val].copy()
        base = balanced_accuracy_score(yv_[val], modelo.predict(Xval.values))
        for g, cols in grupos.items():
            for _ in range(n_repeticiones):
                Xp = Xval.copy()
                orden = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].values[orden]
                caidas[g].append(base - balanced_accuracy_score(yv_[val], modelo.predict(Xp.values)))
    return pd.DataFrame([dict(grupo=g, n_columnas=len(grupos[g]), caida_media=np.mean(v), caida_desvio=np.std(v))
                         for g, v in caidas.items()]).sort_values("caida_media", ascending=False)


# ------------------------------------------------------------------ modelo final

def guardar_final(modelo, nombre, meta):
    import joblib

    rutas.MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, rutas.MODELOS / f"{nombre}.joblib", compress=3)
    (rutas.MODELOS / f"{nombre}.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")


def cargar_final(nombre):
    import joblib

    meta = json.loads((rutas.MODELOS / f"{nombre}.json").read_text(encoding="utf-8"))
    return joblib.load(rutas.MODELOS / f"{nombre}.joblib"), meta


def modelos_disponibles():
    return sorted(p.stem for p in rutas.MODELOS.glob("ml_clf_*.json"))
