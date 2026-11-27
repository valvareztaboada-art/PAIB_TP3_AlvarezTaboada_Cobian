"""Selección de features y reducción de dimensión (Act. 3), siempre ajustadas en train.

Métodos (cada uno devuelve los índices de columnas a conservar):
    varianza      descarta features casi constantes (varianza < umbral tras llevar
                  cada una a [0, 1])
    correlacion   de cada par con |ρ de Spearman| > umbral conserva la primera
    importancia   las k con mayor importancia por impureza de un Random Forest
    permutacion   las k cuya permutación más baja el AUC-PR en imágenes de train
                  separadas (por imagen) para no medir sobre lo que se entrenó
y PCA con las componentes que explican el 95 % de la varianza (dentro del Pipeline).

ColumnasFijas mete la selección dentro del sklearn.Pipeline, así el modelo
guardado recibe las 41 features y elige las suyas.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ColumnasFijas(BaseEstimator, TransformerMixin):
    """Conserva las columnas `columnas` (elegidas antes con datos de train)."""

    def __init__(self, columnas=None):
        self.columnas = columnas

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.columnas]


def por_varianza(X, umbral=0.01):
    rango = X.max(0) - X.min(0)
    Xn = (X - X.min(0)) / np.where(rango > 0, rango, 1)
    return np.flatnonzero(Xn.var(0) >= umbral)


def por_correlacion(X, umbral=0.95, n_max=20000, semilla=0):
    rng = np.random.default_rng(semilla)
    sub = X[rng.choice(len(X), min(n_max, len(X)), replace=False)]
    rho = np.abs(spearmanr(sub).statistic)
    conservar = []
    for j in range(X.shape[1]):
        if all(rho[j, k] <= umbral for k in conservar):
            conservar.append(j)
    return np.array(conservar), rho


def por_importancia(rf, k=10):
    """rf: RandomForestClassifier (o Pipeline que termina en uno) ya entrenado."""
    imp = rf[-1].feature_importances_ if hasattr(rf, "steps") else rf.feature_importances_
    return np.sort(np.argsort(imp)[::-1][:k]), imp


def por_permutacion(modelo, X_sep, y_sep, k=10, repeticiones=3, semilla=0):
    """Importancia por permutación (caída de AUC-PR) en datos de train separados por imagen."""
    r = permutation_importance(modelo, X_sep, y_sep, n_repeats=repeticiones, random_state=semilla, n_jobs=-1,
                               scoring=make_scorer(average_precision_score, response_method="predict_proba"))
    return np.sort(np.argsort(r.importances_mean)[::-1][:k]), r.importances_mean


def con_seleccion(columnas, pipeline):
    """Antepone ColumnasFijas a un Pipeline de segmentacion.construir."""
    return Pipeline([("seleccion", ColumnasFijas(columnas))] + list(pipeline.steps))


def con_pca(pipeline, varianza=0.95):
    """StandardScaler -> PCA(95 %) -> clasificador. El escalado previo es necesario: sin él
    las componentes las dominan las features de mayor rango."""
    clf = pipeline.steps[-1]
    return Pipeline([("escalado", StandardScaler()), ("pca", PCA(n_components=varianza, random_state=0)), clf])
