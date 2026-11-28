"""Vector de descriptores por imagen para la clasificación diagnóstica (Act. 4).

Para cada ROI de tp3.rois (fov, peripapilar, macular, periferia):

  vasculares (desde una máscara de vasos: gold standard o predicha fuera de fold)
      densidad, longitud del esqueleto, bifurcaciones y extremos (por 100 000 px de ROI),
      calibre medio (2·EDT sobre el esqueleto, px de trabajo; la mediana sale cuantizada) y
      tortuosidad mediana de las ramas de ≥ 10 px (tp3.descriptores, que envuelve tp2.structure).
  textura (sobre la imagen preprocesada, canal verde normalizado; no depende de la máscara)
      intensidad media y desvío; LBP uniforme (P=8, R=1 y P=16, R=2): entropía y uniformidad;
      Gabor (λ = 4, 8, 16 px, 4 orientaciones): magnitud media y anisotropía (máx/mín entre
      orientaciones); Wavelet db2: energía de detalle de los niveles 1-3; GLCM (32 niveles,
      distancia 1, definiciones de PyRadiomics): contraste, entropía, energía, IDM, correlación.

Gabor, Wavelet y LBP se calculan una vez sobre la imagen completa y se resumen por ROI (las
ROIs son regiones de una misma imagen; recalcular por ROI cambiaría sólo los bordes).

Nombres de columna: <familia>_<medida>__<roi>, p. ej. vasc_densidad__peripapilar.
"""

import warnings

import numpy as np
import pywt
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern
from skimage.transform import resize

from tp2 import radiomics, texture

from . import descriptores, rois as R

VASCULARES = {
    "densidad": "densidad_vascular",
    "longitud": "longitud_por_area",
    "bifurcaciones": "bifurcaciones_por_area",
    "extremos": "extremos_por_area",
    "calibre": "calibre_medio_px",
    "tortuosidad": "tortuosidad_mediana",
}
LBP = ((8, 1), (16, 2))
GABOR_LAMBDAS = (4, 8, 16)
WAVELET_NIVELES = 3


def familia(columna):
    """'vasc_densidad__macular' -> ('vascular', 'densidad', 'macular'); textura -> su tipo."""
    medida, roi = columna.split("__")
    pref, resto = medida.split("_", 1)
    if pref == "vasc":
        return "vascular", resto, roi
    return resto.split("_", 1)[0], resto, roi


def vasculares(mascara, mascaras_roi):
    salida = {}
    for roi in R.ROIS:
        d = descriptores.descriptores_vasculares(mascara, mascaras_roi[roi])
        for corto, clave in VASCULARES.items():
            salida[f"vasc_{corto}__{roi}"] = d[clave]
    return salida


def _mapas_textura(img, fov):
    """Mapas de la imagen completa que después se resumen por ROI."""
    u8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lbp = {(p, r): local_binary_pattern(u8, p, r, method="uniform").astype(int) for p, r in LBP}
    _, gabor, _ = texture.gabor_bank(img * 255.0, fov, wavelengths=GABOR_LAMBDAS)
    coefs = pywt.wavedec2(img, "db2", mode="symmetric", level=WAVELET_NIVELES)
    detalle = {}
    for n, (h, v, d) in enumerate(coefs[1:]):
        j = WAVELET_NIVELES - n
        detalle[j] = h * h + v * v + d * d
    return u8, lbp, gabor, detalle


def textura(img, mascaras_roi):
    fov = mascaras_roi["fov"]
    u8, lbp, gabor, detalle = _mapas_textura(img, fov)
    salida = {}
    for roi in R.ROIS:
        m = mascaras_roi[roi]
        interior = ndi.binary_erosion(m, iterations=2)
        v = img[m]
        salida[f"tex_intensidad_media__{roi}"] = float(v.mean())
        salida[f"tex_intensidad_desvio__{roi}"] = float(v.std())
        for (p, r), codigos in lbp.items():
            h = np.bincount(codigos[interior], minlength=p + 2).astype(float)
            h /= h.sum()
            nz = h[h > 0]
            salida[f"tex_lbp_p{p}r{r}_entropia__{roi}"] = float(-(nz * np.log2(nz)).sum())
            salida[f"tex_lbp_p{p}r{r}_uniformidad__{roi}"] = float(h @ h)
        for lam in GABOR_LAMBDAS:
            por_angulo = [gabor[f"gabor_l{lam}_a{a}"][m].mean() for a in (0, 45, 90, 135)]
            salida[f"tex_gabor_l{lam}_magnitud__{roi}"] = float(np.mean(por_angulo))
            salida[f"tex_gabor_l{lam}_anisotropia__{roi}"] = float(max(por_angulo) / max(min(por_angulo), 1e-12))
        for j, e in detalle.items():
            soporte = resize(m.astype(float), e.shape, order=0, preserve_range=True, anti_aliasing=False) > 0.5
            salida[f"tex_wavelet_d{j}_energia__{roi}"] = float(e[soporte].mean())
        q, _ = radiomics.discretize(u8.astype(float), m, mode="count", bins=32)
        for k, val in radiomics.glcm_propia(q, m).items():
            salida[f"tex_{k.lower()}__{roi}"] = val
    return salida
