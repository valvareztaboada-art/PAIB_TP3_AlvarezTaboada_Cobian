"""Evaluación rápida sobre la muestra natural de píxeles de validación (Act. 3).

Para comparar muchas variantes (selección de features, PCA, cantidad de anotación,
trazos) no se predicen las imágenes completas: se usan los 20 000 píxeles al azar
por imagen de validación, con la proporción real de vaso. Las métricas se calculan
por imagen y se promedian entre imágenes, como en la evaluación completa.

El umbral se elige en esa misma muestra (máximo Dice medio). Es optimista para
cada variante por igual, así que sirve para compararlas; la cifra final de cada
modelo es la de las imágenes completas (scripts/08) y, al final, la de test.
"""

import numpy as np

from tp3 import datos, metricas as me, postproceso as po

CONJUNTO = "val (muestra natural de píxeles)"


def evaluar(prob, y, grupos, umbral=None):
    """Métricas por imagen a partir de puntajes de píxeles muestreados.

    Devuelve (umbral, lista de dicts por imagen con imagen_id, grupo, Dice, IoU,
    Se, Sp, ..., AUC-ROC y AUC-PR).
    """
    prob, y, grupos = np.asarray(prob), np.asarray(y).astype(bool), np.asarray(grupos)
    ids = list(dict.fromkeys(grupos))
    P = [prob[grupos == i] for i in ids]
    Y = [y[grupos == i] for i in ids]
    F = [np.ones(len(a), bool) for a in Y]
    if umbral is None:
        umbral, _ = po.elegir_umbral(P, Y, F)
    por_imagen = []
    for i, p, g, f in zip(ids, P, Y, F):
        m = me.metricas_segmentacion(p >= umbral, g, f)
        m.update(me.metricas_umbral_libre(p, g, f))
        por_imagen.append(dict(imagen_id=str(i), grupo=datos.grupo_de(str(i)), **m))
    return float(umbral), por_imagen


def resumen(por_imagen):
    """dict con la media entre imágenes de las métricas principales."""
    claves = ("dice", "iou", "sensibilidad", "especificidad", "auc_pr", "auc_roc")
    return {k: float(np.mean([m[k] for m in por_imagen])) for k in claves} | {
        "dice_desvio": float(np.std([m["dice"] for m in por_imagen], ddof=1))}
