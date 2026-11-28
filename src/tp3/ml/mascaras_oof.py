"""Máscaras de vasos predichas "fuera de fold" para los descriptores de la Act. 4.

Para calcular los descriptores vasculares desde la segmentación predicha sin leakage, la
máscara de cada imagen de desarrollo la produce un segmentador que NO vio esa imagen:

    fold k de desarrollo  Random Forest de la Act. 3 (mismos hiperparámetros, umbral y
                          limpieza) reentrenado con las imágenes de los otros 4 folds.
                          Para el fold 0 es exactamente el modelo final de la Act. 3
                          (entrenado con los folds 1-4), que se reutiliza.
    test                  el modelo final de la Act. 3 (no vio ninguna imagen de test).

Así las máscaras de desarrollo tienen la calidad que tendrá una imagen nueva, y el
clasificador de la Act. 4 se entrena con descriptores como los que verá en test.

Umbral y limpieza quedan fijos en los de la Act. 3 (elegidos en el fold 0): son
hiperparámetros del segmentador, no se reajustan por fold.

Salidas: resultados/act4/mascaras_oof/<id>.png (máscara) y
data/procesado/f<factor>/act4/prob_oof/<id>.npy (probabilidad, float16, no versionada).
"""

import json

import numpy as np
from PIL import Image

from tp3 import postproceso as po, preproceso as pp, rutas, splits

from . import muestreo, segmentacion as sg

MODELO_BASE = "ml_seg_rf"
CARPETA_MASCARAS = rutas.RESULTADOS / "act4" / "mascaras_oof"


def carpeta_prob(cfg=None):
    cfg = cfg or pp.leer_config()
    return pp.carpeta_cache(cfg["parametros"]) / "act4" / "prob_oof"


def ruta_mascara(id_imagen):
    return CARPETA_MASCARAS / f"{id_imagen}.png"


def cargar_mascara(id_imagen):
    ruta = ruta_mascara(id_imagen)
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}: correr `pixi run act4-mascaras`.")
    return np.asarray(Image.open(ruta)) > 0


def origen(id_imagen, s=None):
    """Qué modelo predice la imagen: ('fold', k) para desarrollo o ('test', None)."""
    s = s or splits.leer_split()
    if id_imagen in s["test"]:
        return "test", None
    return "fold", splits.fold_de(id_imagen, s)


def plan(s=None):
    """{nombre del modelo: (imágenes de entrenamiento, imágenes a predecir)}."""
    s = s or splits.leer_split()
    folds = s["folds"]
    salida = {MODELO_BASE: (s["segmentacion"]["train"], list(folds[0]) + list(s["test"]))}
    for k in range(1, len(folds)):
        entrenamiento = [i for j, f in enumerate(folds) if j != k for i in f]
        salida[f"oof_fold{k}"] = (entrenamiento, list(folds[k]))
    return salida


def parametros_base():
    """Hiperparámetros, umbral y limpieza del Random Forest final de la Act. 3."""
    _, meta = sg.cargar(MODELO_BASE)
    import pandas as pd

    m = pd.read_csv(rutas.RESULTADOS / "act3" / "mejores_modelos.csv").set_index("familia").loc["rf"]
    hiper = json.loads(m.hiperparametros)
    limpieza = po.parametros(float(m.umbral), int(m.apertura), int(m.cierre), int(m.min_objeto))
    return hiper, limpieza, meta


def entrenar(ids_entrenamiento, hiper, cfg=None):
    X, y, _, _ = muestreo.cargar_muestras(ids_entrenamiento, "bal", cfg)
    return sg.construir("rf", **hiper).fit(X, y)


def guardar_prediccion(id_imagen, prob, mascara, cfg=None):
    CARPETA_MASCARAS.mkdir(parents=True, exist_ok=True)
    carpeta = carpeta_prob(cfg)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / f"{id_imagen}.npy", prob.astype(np.float16))
    Image.fromarray(mascara.astype(np.uint8) * 255).save(ruta_mascara(id_imagen))
