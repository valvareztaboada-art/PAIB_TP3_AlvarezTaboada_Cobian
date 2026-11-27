"""Del mapa de probabilidad a la máscara final, igual para ML clásico y Deep Learning.

    prob (float [0,1], HxW) --umbral--> máscara --apertura--> --cierre--> --objetos pequeños--> máscara final

Orden de la limpieza: la apertura borra puntos aislados de falsos positivos; el
cierre después reconecta cortes cortos de los vasos (si fuera antes, uniría también
los puntos a los vasos vecinos); por último se eliminan los componentes que siguen
siendo demasiado chicos para ser vasos. Todo se recorta al FOV.

El umbral y los parámetros de limpieza se eligen en validación (elegir_umbral,
elegir_limpieza), nunca en test. Con muestreo balanceado de píxeles la probabilidad
queda calibrada a un prior 50/50, así que 0,5 no es el umbral adecuado.
"""

import itertools

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, remove_small_objects

from .metricas import metricas_segmentacion

N_BINS = 1000  # resolución del barrido de umbrales: 0,001


def binarizar(prob, umbral):
    return np.asarray(prob) >= umbral


def limpiar(mascara, fov, apertura=0, cierre=0, min_objeto=0):
    """Apertura y cierre con disco de radio dado (px) y eliminación de componentes < min_objeto px."""
    m = np.asarray(mascara, bool) & fov
    if apertura:
        m = ndi.binary_opening(m, structure=disk(int(apertura)))
    if cierre:
        m = ndi.binary_closing(m, structure=disk(int(cierre)))
    if min_objeto:
        m = remove_small_objects(m, min_size=int(min_objeto), connectivity=2)
    return m & fov


def postprocesar(prob, fov, umbral, apertura=0, cierre=0, min_objeto=0):
    """Máscara final a partir del mapa de probabilidad."""
    return limpiar(binarizar(prob, umbral), fov, apertura, cierre, min_objeto)


def parametros(umbral, apertura=0, cierre=0, min_objeto=0):
    """Dict que se guarda junto al modelo y en el CSV de experimentos."""
    return dict(umbral=float(umbral), apertura=int(apertura), cierre=int(cierre), min_objeto=int(min_objeto))


# ------------------------------------------------------------------
# Selección en validación
# ------------------------------------------------------------------

def _histogramas(prob, gt, fov):
    """Conteo de probabilidades de vaso y de fondo dentro del FOV en N_BINS intervalos."""
    p = np.clip(np.asarray(prob, float)[fov], 0, 1)
    g = np.asarray(gt, bool)[fov]
    k = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
    return np.bincount(k[g], minlength=N_BINS), np.bincount(k[~g], minlength=N_BINS)


def curva_umbral(probs, gts, fovs):
    """Dice, sensibilidad y especificidad medios entre imágenes para cada umbral 0,000–0,999.

    Vectorizado: TP(u) = vasos con p >= u, sale de la suma acumulada desde arriba
    del histograma; no se binariza la imagen 1000 veces. Devuelve un DataFrame.
    """
    import pandas as pd

    umbrales = np.arange(N_BINS) / N_BINS
    dice, sen, esp = [], [], []
    for prob, gt, fov in zip(probs, gts, fovs):
        hv, hf = _histogramas(prob, gt, fov)
        tp = np.cumsum(hv[::-1])[::-1]
        fp = np.cumsum(hf[::-1])[::-1]
        fn = hv.sum() - tp
        tn = hf.sum() - fp
        with np.errstate(invalid="ignore", divide="ignore"):
            dice.append(2 * tp / (2 * tp + fp + fn))
            sen.append(tp / (tp + fn))
            esp.append(tn / (tn + fp))
    return pd.DataFrame(dict(
        umbral=umbrales,
        dice=np.nanmean(dice, axis=0),
        dice_desvio=np.nanstd(dice, axis=0, ddof=1) if len(dice) > 1 else np.nan,
        sensibilidad=np.nanmean(sen, axis=0),
        especificidad=np.nanmean(esp, axis=0),
    ))


def elegir_umbral(probs, gts, fovs):
    """Umbral que maximiza el Dice medio por imagen en validación. Devuelve (umbral, curva)."""
    curva = curva_umbral(probs, gts, fovs)
    mejor = curva.loc[curva["dice"].idxmax()]
    return float(mejor["umbral"]), curva


def elegir_limpieza(probs, gts, fovs, umbral, aperturas=(0, 1), cierres=(0, 1),
                    min_objetos=(0, 10, 30, 50, 100, 200, 400), tolerancia=1e-3):
    """Grilla de limpieza morfológica con el umbral ya fijado; maximiza el Dice medio.

    Devuelve (mejores parámetros, DataFrame con todas las combinaciones). Entre las
    combinaciones a menos de `tolerancia` del mejor Dice se elige la más simple
    (menos operaciones) y, a igualdad, la menos agresiva (parámetros más chicos):
    un objeto mínimo grande borra también fragmentos aislados de vasos finos
    verdaderos, algo que el Dice casi no penaliza pero la estructura sí.
    """
    import pandas as pd

    mascaras = [binarizar(p, umbral) for p in probs]
    filas = []
    for a, c, m in itertools.product(aperturas, cierres, min_objetos):
        dices = [metricas_segmentacion(limpiar(b, f, a, c, m), g, f)["dice"]
                 for b, g, f in zip(mascaras, gts, fovs)]
        filas.append(dict(apertura=a, cierre=c, min_objeto=m,
                          dice=float(np.mean(dices)), complejidad=(a > 0) + (c > 0) + (m > 0)))
    tabla = pd.DataFrame(filas)
    # Diferencias de Dice menores a la tolerancia no justifican una operación más.
    cand = tabla[tabla["dice"] >= tabla["dice"].max() - tolerancia]
    mejor = cand.sort_values(["complejidad", "min_objeto", "cierre", "apertura"]).iloc[0]
    return parametros(umbral, mejor.apertura, mejor.cierre, mejor.min_objeto), tabla
