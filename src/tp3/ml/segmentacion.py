"""Segmentación de vasos por píxel con ML clásico (Act. 3): k-NN, SVM y Random Forest.

Cada modelo es un sklearn.Pipeline, así el escalado (y la selección o el PCA, si se
usan) se ajusta sólo con los datos de entrenamiento y se aplica igual a validación,
test y a cualquier imagen nueva:

    k-NN   StandardScaler -> KNeighborsClassifier
    SVM    StandardScaler -> SVC
    RF     RandomForestClassifier (sin escalado)

Por qué escalar: k-NN decide por distancias y la SVM por productos internos o
distancias en el kernel RBF; una feature con rango grande (p. ej. el desvío local o
un Gabor de λ grande) dominaría sobre las demás. Un árbol compara una feature por
vez contra un umbral, y cualquier transformación monótona deja los mismos cortes:
el Random Forest no lo necesita.

Probabilidad de vaso: k-NN y RF dan predict_proba. Para la SVM se usa la función de
decisión pasada por una sigmoide (monótona: ordena igual que la SVM). No es una
probabilidad calibrada, pero el umbral se elige en validación igual que en los otros
modelos; la calibración de Platt multiplicaría por 5 el entrenamiento.
"""

import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tp3 import rutas

from . import features

# Píxeles por imagen de entrenamiento que usa cada familia (muestra balanceada de 4000).
# k-NN y SVM: su costo de predicción crece con el entrenamiento (todos los puntos o los
# vectores soporte) y hay que predecir ~1,7 M píxeles por imagen.
N_POR_IMAGEN = {"knn": 500, "svm": 500, "rf": None}
GRILLAS = {
    "knn": [dict(n_neighbors=k, weights=w) for k in (5, 15, 31, 61) for w in ("uniform", "distance")],
    "svm": [dict(kernel="linear", C=c) for c in (0.1, 1, 10)]
           + [dict(kernel="rbf", C=c, gamma="scale") for c in (0.1, 1, 10)],
    "rf": [dict(n_estimators=n, max_depth=d, min_samples_leaf=m)
           for n in (100, 300) for d in (10, 20, None) for m in (1, 5)],
}
NOMBRES = {"knn": "k-NN", "svm": "SVM", "rf": "Random Forest"}


def construir(familia, **hiper):
    if familia == "knn":
        return Pipeline([("escalado", StandardScaler()), ("modelo", KNeighborsClassifier(n_jobs=-1, **hiper))])
    if familia == "svm":
        return Pipeline([("escalado", StandardScaler()), ("modelo", SVC(cache_size=1000, random_state=0, **hiper))])
    if familia == "rf":
        return Pipeline([("modelo", RandomForestClassifier(n_jobs=-1, random_state=0, **hiper))])
    raise ValueError(familia)


def escalado(familia):
    return "no (árboles)" if familia == "rf" else "StandardScaler (ajustado en train)"


def puntaje(modelo, X):
    """Probabilidad (o puntaje en [0,1]) de vaso para cada fila de X."""
    if not _es_svm(modelo):
        return modelo.predict_proba(X)[:, 1].astype(np.float32)
    if len(X) > 20_000:
        # libsvm predice con un solo núcleo (~470 s por millón de píxeles con RBF):
        # se reparte en bloques entre procesos. Mismo modelo, mismo resultado.
        from joblib import Parallel, delayed

        bloques = np.array_split(X, 12)
        return np.concatenate(Parallel(n_jobs=-1)(delayed(_puntaje_svm)(modelo, b) for b in bloques))
    return _puntaje_svm(modelo, X)


def _puntaje_svm(modelo, X):
    d = modelo.decision_function(X)
    return (1 / (1 + np.exp(-d))).astype(np.float32)


def _es_svm(modelo):
    return isinstance(modelo[-1], SVC)


def predecir_mapa(modelo, img, fov, columnas=None, bloque=200_000):
    """Mapa de probabilidad de vaso de una imagen preprocesada (0 fuera del FOV).

    `columnas`: índices de features a usar si el modelo se entrenó con un subconjunto.
    Devuelve (prob float32 HxW, segundos de inferencia sin contar las features).
    """
    stack, _ = features.calcular_stack(img, fov)
    return predecir_desde_stack(modelo, stack, fov, columnas, bloque)


def predecir_desde_stack(modelo, stack, fov, columnas=None, bloque=200_000):
    """Como predecir_mapa, con el stack de features ya calculado (para reutilizarlo entre modelos)."""
    X = stack[fov]
    if columnas is not None:
        X = X[:, columnas]
    t = time.time()
    p = np.concatenate([puntaje(modelo, X[k:k + bloque]) for k in range(0, len(X), bloque)])
    prob = np.zeros(fov.shape, np.float32)
    prob[fov] = p
    return prob, time.time() - t


# ------------------------------------------------------------------ persistencia

def guardar(modelo, nombre, meta):
    """modelos/<nombre>.joblib + modelos/<nombre>.json (configuración, umbral, limpieza, métricas)."""
    import joblib

    rutas.MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, rutas.MODELOS / f"{nombre}.joblib", compress=3)
    (rutas.MODELOS / f"{nombre}.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")


def cargar(nombre):
    import joblib

    meta = json.loads((rutas.MODELOS / f"{nombre}.json").read_text(encoding="utf-8"))
    return joblib.load(rutas.MODELOS / f"{nombre}.joblib"), meta


def modelos_disponibles():
    return sorted(p.stem for p in rutas.MODELOS.glob("ml_seg_*.json"))
