"""ROIs anatómicas de cada imagen para la Act. 4, a partir de config/landmarks.csv.

    peripapilar  anillo entre 1 y 2 radios de disco alrededor del centro del disco
                 (la zona donde el glaucoma adelgaza la capa de fibras y afina los vasos)
    macular      círculo de 1 diámetro de disco de radio centrado en la fóvea
                 (zona avascular foveal + arcadas finas; donde aparecen exudados y
                 microaneurismas de la retinopatía diabética)
    periferia    el resto del FOV, sin el disco ni las dos ROIs anteriores
    fov          todo el campo de visión (descriptores globales)

Todas recortadas al FOV, a la resolución de trabajo. El disco óptico en sí (r < 1 radio)
queda fuera de las tres ROIs: es muy brillante y domina la textura.
"""

import numpy as np

from . import landmarks, preproceso as pp

ROIS = ("fov", "peripapilar", "macular", "periferia")
ETIQUETAS = {"peripapilar": 1, "macular": 2, "periferia": 3}
RADIOS_PERIPAPILAR = (1.0, 2.0)  # en radios de disco
RADIO_MACULAR_DD = 1.0           # en diámetros de disco


def geometria(id_imagen, factor=None, tabla=None):
    """(disco_fila, disco_col, radio_disco, fovea_fila, fovea_col) en px de trabajo."""
    factor = factor or pp.leer_config()["parametros"]["factor"]
    t = (tabla if tabla is not None else landmarks.leer()).set_index("imagen_id")
    r = t.loc[id_imagen]
    return (r.disco_fila / factor, r.disco_col / factor, r.disco_diam / factor / 2,
            r.fovea_fila / factor, r.fovea_col / factor)


def mascaras(fov, disco_fila, disco_col, radio_disco, fovea_fila, fovea_col):
    """Diccionario {roi: máscara booleana} con las ROIs de ROIS."""
    fov = np.asarray(fov, bool)
    yy, xx = np.indices(fov.shape)
    d_disco = np.hypot(yy - disco_fila, xx - disco_col) / radio_disco
    d_fovea = np.hypot(yy - fovea_fila, xx - fovea_col) / (2 * radio_disco)
    a, b = RADIOS_PERIPAPILAR
    peri = fov & (d_disco >= a) & (d_disco < b)
    mac = fov & (d_fovea < RADIO_MACULAR_DD) & ~peri & (d_disco >= a)
    resto = fov & (d_disco >= a) & ~peri & ~mac
    return dict(fov=fov, peripapilar=peri, macular=mac, periferia=resto)


def rois_imagen(id_imagen, fov, factor=None, tabla=None):
    return mascaras(fov, *geometria(id_imagen, factor, tabla))


def etiquetas(m):
    """Imagen de etiquetas (0 = fuera, 1 peripapilar, 2 macular, 3 periferia) para Napari."""
    lab = np.zeros(m["fov"].shape, np.uint8)
    for nombre, v in ETIQUETAS.items():
        lab[m[nombre]] = v
    return lab
