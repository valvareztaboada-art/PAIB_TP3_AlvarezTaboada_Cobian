"""Mediciones de la Act. 1 que justifican el preprocesamiento.

    contraste_canales  CNR vaso/fondo por canal con el gold standard
    calibres           diámetro de los vasos sobre el esqueleto (2 × distancia al fondo)
    efecto_submuestreo cuánto esqueleto sobrevive al submuestrear, por calibre

Todo a resolución nativa y dentro del FOV.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from . import preproceso as pp

CANALES_ANALIZADOS = ("rojo", "verde", "azul", "gris")
# Intervalos de calibre nativo (px) para separar vasos finos de gruesos.
BORDES_CALIBRE = (0, 3, 5, 8, np.inf)
ETIQUETAS_CALIBRE = ("<=3", "3-5", "5-8", ">8")


def fondo_local(gt, fov, desde=3, hasta=10):
    """Anillo de fondo alrededor de los vasos, entre `desde` y `hasta` px de su borde.

    Se excluyen los píxeles de transición pegados al vaso y se evita comparar
    contra fondo lejano: así el contraste no queda dominado por el gradiente de
    iluminación ni por el disco óptico.
    """
    cerca = ndi.binary_dilation(gt, iterations=hasta)
    pegado = ndi.binary_dilation(gt, iterations=desde)
    return fov & cerca & ~pegado


def contraste_canales(rgb, gt, fov):
    """Por canal: medias de vaso y del fondo local, desvío del fondo local y
    CNR = (μ_fondo − μ_vaso) / σ_fondo. Los vasos son más oscuros que el fondo,
    por eso el signo.
    """
    vaso = gt & fov
    fondo = fondo_local(gt, fov)
    filas = []
    for nombre in CANALES_ANALIZADOS:
        c = pp.canal(rgb, nombre)
        mv, mf, sf = float(c[vaso].mean()), float(c[fondo].mean()), float(c[fondo].std())
        filas.append(
            dict(
                canal=nombre,
                media_vaso=mv,
                media_fondo=mf,
                desvio_fondo=sf,
                cnr=(mf - mv) / sf if sf > 0 else np.nan,
                contraste_relativo=(mf - mv) / mf if mf > 0 else np.nan,
            )
        )
    return filas


def calibres(gt):
    """Esqueleto del gold standard y diámetro local en cada píxel del esqueleto.

    Diámetro = 2 × distancia euclídea al fondo, la misma convención que
    tp2.structure.vascular (diametro_edt_eje).
    """
    gt = np.asarray(gt, bool)
    distancia = ndi.distance_transform_edt(np.pad(gt, 1))[1:-1, 1:-1]
    esqueleto = skeletonize(gt)
    return esqueleto, 2 * distancia[esqueleto]


def _clase_calibre(diametros):
    return np.digitize(diametros, BORDES_CALIBRE[1:-1], right=True)


def efecto_submuestreo(gt, fov, esqueleto, diametros, factor, umbral):
    """Qué se conserva del gold standard al submuestrear por `factor`.

    - retencion_longitud: largo del esqueleto submuestreado (× factor) / largo nativo
    - retencion_<calibre>: fracción de los píxeles del esqueleto nativo de ese
      calibre que siguen marcados como vaso en la máscara submuestreada
    - componentes_relativos: componentes conexas tras submuestrear / nativas
      (>1 indica fragmentación de la red)
    - fraccion_vaso_fov: proporción de vaso dentro del FOV a esa resolución
    """
    gt_f = pp.submuestrear_mascara(gt, factor, umbral)
    fov_f = pp.submuestrear_fov(fov, factor)
    gt_f &= fov_f
    esq_f = skeletonize(gt_f) if factor > 1 else esqueleto
    alto, ancho = gt.shape
    af, wf = gt_f.shape
    filas, cols = np.nonzero(esqueleto)
    cubierto = gt_f[
        np.minimum((filas * af) // alto, af - 1), np.minimum((cols * wf) // ancho, wf - 1)
    ]
    clase = _clase_calibre(diametros)
    estructura = np.ones((3, 3), bool)
    n_nativo = ndi.label(gt, structure=estructura)[1]
    n_f = ndi.label(gt_f, structure=estructura)[1]
    fila = dict(
        factor=factor,
        umbral_gt=umbral,
        alto=af,
        ancho=wf,
        retencion_longitud=float(esq_f.sum() * factor / esqueleto.sum()),
        componentes_relativos=n_f / n_nativo if n_nativo else np.nan,
        fraccion_vaso_fov=float(gt_f.sum() / fov_f.sum()),
    )
    for k, etiqueta in enumerate(ETIQUETAS_CALIBRE):
        sel = clase == k
        fila[f"retencion_{etiqueta}"] = float(cubierto[sel].mean()) if sel.any() else np.nan
    return fila
