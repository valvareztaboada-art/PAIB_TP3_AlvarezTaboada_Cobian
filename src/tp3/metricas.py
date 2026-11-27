"""Métricas comunes a ML clásico y Deep Learning.

Segmentación (siempre dentro del FOV, a la resolución de trabajo):
    confusion, metricas_segmentacion   Dice, IoU, sensibilidad, especificidad, precisión, accuracy
    metricas_umbral_libre              AUC-ROC y AUC-PR del mapa de probabilidad (sin umbral)
    resumir                            media y desvío por imagen, global y por grupo
    mapa_tp_fp_fn                      capa Labels con aciertos y errores (1 TP, 2 FP, 3 FN)
    entropia, margen                   incertidumbre por píxel del mapa de probabilidad

Clasificación (unidad = imagen):
    metricas_clasificacion             matriz de confusión; Se, Sp, precisión y F1 por clase

Accuracy se informa sólo para mostrar por qué no alcanza: con ~10 % de vaso,
predecir todo fondo da ~90 % de accuracy y Dice 0.
"""

import numpy as np

from .datos import CLASES

# Capa de aciertos y errores: valor -> (nombre, color). TN queda transparente.
ETIQUETAS_TP_FP_FN = {1: ("TP", "#1baf7a"), 2: ("FP", "#eb6834"), 3: ("FN", "#2a78d6")}
METRICAS_SEG = ("dice", "iou", "sensibilidad", "especificidad", "precision", "accuracy")


# ------------------------------------------------------------------
# Segmentación
# ------------------------------------------------------------------

def _validar(pred, gt, fov):
    pred, gt, fov = (np.asarray(a, bool) for a in (pred, gt, fov))
    if not (pred.shape == gt.shape == fov.shape):
        raise ValueError(f"Tamaños distintos: pred {pred.shape}, gt {gt.shape}, fov {fov.shape}")
    if not fov.any():
        raise ValueError("FOV vacío.")
    return pred, gt, fov


def confusion(pred, gt, fov):
    """Conteos TP, FP, FN, TN dentro del FOV."""
    pred, gt, fov = _validar(pred, gt, fov)
    p, g = pred[fov], gt[fov]
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def _de_conteos(tp, fp, fn, tn):
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    return dict(
        dice=div(2 * tp, 2 * tp + fp + fn),
        iou=div(tp, tp + fp + fn),
        sensibilidad=div(tp, tp + fn),
        especificidad=div(tn, tn + fp),
        precision=div(tp, tp + fp),
        accuracy=div(tp + tn, tp + fp + fn + tn),
    )


def metricas_segmentacion(pred, gt, fov):
    """Métricas por píxel de una máscara binaria contra el gold standard, dentro del FOV."""
    c = confusion(pred, gt, fov)
    return dict(**_de_conteos(**c), **c, n_pixeles_fov=sum(c.values()))


def metricas_umbral_libre(prob, gt, fov, max_pixeles=None, semilla=0):
    """AUC-ROC y AUC-PR (average precision) del mapa de probabilidad dentro del FOV.

    No dependen del umbral: sirven para comparar modelos o hiperparámetros antes
    de fijarlo. AUC-PR es la más informativa con clases desbalanceadas.
    `max_pixeles` submuestrea al azar (estratificado no hace falta: AUC es invariante).
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    prob = np.asarray(prob, float)
    _, gt, fov = _validar(prob > 0, gt, fov)
    p, g = prob[fov], gt[fov]
    if max_pixeles and p.size > max_pixeles:
        idx = np.random.default_rng(semilla).choice(p.size, max_pixeles, replace=False)
        p, g = p[idx], g[idx]
    if g.all() or not g.any():
        return dict(auc_roc=np.nan, auc_pr=np.nan)
    return dict(auc_roc=float(roc_auc_score(g, p)), auc_pr=float(average_precision_score(g, p)))


def resumir(filas, metricas=METRICAS_SEG, por="grupo"):
    """Media y desvío entre imágenes (cada imagen pesa lo mismo), global y por `por`.

    `filas`: lista de dicts con `por` y las métricas. Devuelve un DataFrame con
    una fila 'todas' y una por valor de `por`; columnas <métrica>_media y <métrica>_desvio.
    """
    import pandas as pd

    df = pd.DataFrame(filas)
    partes = [("todas", df)] + ([(k, g) for k, g in df.groupby(por)] if por in df else [])
    salida = []
    for nombre, d in partes:
        fila = {por: nombre, "n_imagenes": len(d)}
        for m in metricas:
            if m in d:
                fila[f"{m}_media"] = float(d[m].mean())
                fila[f"{m}_desvio"] = float(d[m].std(ddof=1)) if len(d) > 1 else np.nan
        salida.append(fila)
    return pd.DataFrame(salida)


def mapa_tp_fp_fn(pred, gt, fov):
    """uint8: 0 fondo correcto o fuera del FOV, 1 TP, 2 FP, 3 FN (ver ETIQUETAS_TP_FP_FN)."""
    pred, gt, fov = _validar(pred, gt, fov)
    m = np.zeros(pred.shape, np.uint8)
    m[pred & gt & fov] = 1
    m[pred & ~gt & fov] = 2
    m[~pred & gt & fov] = 3
    return m


def colores_tp_fp_fn():
    """Diccionario de colores para napari: viewer.add_labels(m, colormap=colores_tp_fp_fn())."""
    return {0: "transparent", None: "transparent", **{k: c for k, (_, c) in ETIQUETAS_TP_FP_FN.items()}}


def entropia(prob):
    """Entropía binaria en bits: 0 cuando el modelo está seguro, 1 cuando p = 0,5."""
    p = np.clip(np.asarray(prob, float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def margen(prob):
    """|p(vaso) − p(fondo)| = |2p − 1|: 1 seguro, 0 máxima duda."""
    return np.abs(2 * np.asarray(prob, float) - 1)


# ------------------------------------------------------------------
# Clasificación
# ------------------------------------------------------------------

def metricas_clasificacion(y_real, y_pred, clases=CLASES):
    """Matriz de confusión y métricas por clase (uno contra el resto).

    Devuelve dict con:
        matriz            lista de listas, filas = real, columnas = predicho, en orden `clases`
        por_clase         {clase: dict(sensibilidad, especificidad, precision, f1, soporte)}
        accuracy, accuracy_balanceada, f1_macro
    """
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    idx = {c: k for k, c in enumerate(clases)}
    desconocidas = (set(y_real) | set(y_pred)) - set(clases)
    if desconocidas:
        raise ValueError(f"Clases desconocidas: {desconocidas}")
    n = len(clases)
    matriz = np.zeros((n, n), int)
    for r, p in zip(y_real, y_pred):
        matriz[idx[r], idx[p]] += 1
    total = matriz.sum()
    por_clase = {}
    for c, k in idx.items():
        tp = matriz[k, k]
        fn = matriz[k].sum() - tp
        fp = matriz[:, k].sum() - tp
        tn = total - tp - fn - fp
        m = _de_conteos(tp, fp, fn, tn)
        prec, sen = m["precision"], m["sensibilidad"]
        f1 = 2 * prec * sen / (prec + sen) if prec + sen > 0 else 0.0
        por_clase[c] = dict(sensibilidad=sen, especificidad=m["especificidad"], precision=prec,
                            f1=f1, soporte=int(matriz[k].sum()))
    sensibilidades = [v["sensibilidad"] for v in por_clase.values() if v["soporte"]]
    return dict(
        matriz=matriz.tolist(),
        clases=list(clases),
        por_clase=por_clase,
        accuracy=float(np.trace(matriz) / total) if total else np.nan,
        accuracy_balanceada=float(np.mean(sensibilidades)) if sensibilidades else np.nan,
        f1_macro=float(np.nanmean([v["f1"] for v in por_clase.values()])),
    )
