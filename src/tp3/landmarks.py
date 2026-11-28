"""Disco óptico y fóvea de cada imagen (para las ROIs de la Act. 4): config/landmarks.csv.

    disco  centro y diámetro de los expertos de HRF (data/manifest.csv); en las imágenes
           donde los dos expertos no coinciden (02_g, 02_dr) se revisa a mano.
    fóvea  no viene en HRF: se propone automáticamente (zona más oscura a 1,8-3,2
           diámetros de disco del disco, hacia el centro de la imagen) y se revisa a mano
           en el widget (Datos › Disco óptico y fóvea).

Coordenadas en píxeles de la imagen NATIVA (fila, columna), como el manifiesto; las
herramientas las pasan a la resolución de trabajo dividiendo por el factor.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import preproceso as pp, rutas

COLUMNAS = ["imagen_id", "disco_fila", "disco_col", "disco_diam", "fovea_fila", "fovea_col",
            "origen_disco", "origen_fovea", "revisado", "nota"]


def proponer_fovea(img, fov, disco_fila, disco_col, diam):
    """Fóvea propuesta (fila, col) en las coordenadas de `img`: mínimo de la imagen muy suavizada.

    Región de búsqueda: entre 1,8 y 3,2 diámetros de disco del centro del disco, hacia el
    centro de la imagen en sentido horizontal (la fóvea es temporal al disco) y a menos de
    0,8 diámetros en sentido vertical. El suavizado (σ = diámetro / 4) borra los vasos y
    deja la depresión macular.
    """
    alto, ancho = img.shape
    suave = ndi.gaussian_filter(np.asarray(img, np.float64), diam / 4)
    filas, cols = np.mgrid[0:alto, 0:ancho]
    dist = np.hypot(filas - disco_fila, cols - disco_col)
    hacia_centro = np.sign(ancho / 2 - disco_col) * (cols - disco_col) > 0
    region = ((dist >= 1.8 * diam) & (dist <= 3.2 * diam) & hacia_centro
              & (np.abs(filas - disco_fila) <= 0.8 * diam) & pp.erosionar_fov(fov, int(diam / 4)))
    if not region.any():
        return float("nan"), float("nan")
    k = np.argmin(np.where(region, suave, np.inf))
    return float(k // ancho), float(k % ancho)


def generar_propuestas(ids=None, progreso=None):
    """Tabla de landmarks con el disco de los expertos y la fóvea propuesta (sin revisar)."""
    cfg = pp.leer_config()
    f = cfg["parametros"]["factor"]
    m = pd.read_csv(rutas.MANIFEST).set_index("imagen_id")
    filas = []
    for i in ids or list(m.index):
        r = pp.cargar_preprocesada(i, cfg)
        d = m.loc[i]
        ff, fc = proponer_fovea(r["img"], r["fov"], d.disco_fila / f, d.disco_col / f, d.disco_diam / f)
        discrepa = bool(d.get("disco_discrepancia", False))
        filas.append(dict(
            imagen_id=i, disco_fila=float(d.disco_fila), disco_col=float(d.disco_col),
            disco_diam=float(d.disco_diam), fovea_fila=ff * f, fovea_col=fc * f,
            origen_disco="experto A (los dos expertos no coinciden)" if discrepa else "promedio de los dos expertos",
            origen_fovea="propuesta automática", revisado=False,
            nota="revisar el disco: los expertos no coinciden" if discrepa else ""))
        if progreso:
            progreso(i)
    return pd.DataFrame(filas, columns=COLUMNAS)


def leer(ruta=None):
    ruta = ruta or rutas.LANDMARKS
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}: correr `pixi run landmarks`.")
    t = pd.read_csv(ruta, dtype={"nota": str}).fillna({"nota": ""})
    t["revisado"] = t["revisado"].astype(str).str.lower().isin(("true", "1", "sí", "si"))
    return t


def guardar(tabla, ruta=None):
    ruta = ruta or rutas.LANDMARKS
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla[COLUMNAS].to_csv(ruta, index=False)
    return ruta


def actualizar(i, disco=None, fovea=None, disco_diam=None, ruta=None):
    """Guarda la revisión de una imagen. `disco` y `fovea` = (fila, col) nativos."""
    t = leer(ruta).set_index("imagen_id")
    if disco is not None:
        cambio = np.hypot(disco[0] - t.at[i, "disco_fila"], disco[1] - t.at[i, "disco_col"]) > 2
        t.at[i, "disco_fila"], t.at[i, "disco_col"] = disco
        if cambio:
            t.at[i, "origen_disco"] = "corregido a mano"
    if disco_diam is not None:
        t.at[i, "disco_diam"] = disco_diam
    if fovea is not None:
        cambio = np.hypot(fovea[0] - t.at[i, "fovea_fila"], fovea[1] - t.at[i, "fovea_col"]) > 2
        t.at[i, "fovea_fila"], t.at[i, "fovea_col"] = fovea
        t.at[i, "origen_fovea"] = "corregida a mano" if cambio else "propuesta automática, revisada"
    t.at[i, "revisado"] = True
    return guardar(t.reset_index(), ruta)
