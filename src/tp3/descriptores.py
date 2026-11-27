"""Descriptores de estructura vascular de una máscara (Act. 4 y Act. 7).

Envuelve tp2.structure.vascular (esqueleto, grafo de ramas, extremos, bifurcaciones,
diámetro sobre el eje medial y tortuosidad) y normaliza por el área del FOV para
poder comparar imágenes. A la resolución de trabajo (×2), ~3 s por imagen.

    descriptores_vasculares(mascara, fov)   descriptores de una máscara
    comparar_estructura(pred, gt, fov)      los mismos sobre predicción y referencia, con su error
"""

import numpy as np

from tp2 import structure

# Ramas más cortas no dan una tortuosidad interpretable (cuerda casi igual al largo,
# o ruido de esqueletización en los cruces).
LONGITUD_MIN_RAMA_PX = 10
POR_AREA = 1e5  # densidades expresadas por cada 100 000 px de FOV


def descriptores_vasculares(mascara, fov, poda_px=0):
    """Densidad, longitud, ramificación, calibre y tortuosidad de la red, en px de trabajo.

    `poda_px`: elimina ramas terminales más cortas (ruido del esqueleto); 0 = sin poda.
    """
    m = np.asarray(mascara, bool) & np.asarray(fov, bool)
    area_fov = int(np.count_nonzero(fov))
    if not m.any():
        return dict(densidad_vascular=0.0, longitud_esqueleto_px=0.0, longitud_por_area=0.0,
                    n_bifurcaciones=0, n_extremos=0, n_ramas=0, bifurcaciones_por_area=0.0,
                    extremos_por_area=0.0, calibre_medio_px=np.nan, calibre_mediano_px=np.nan,
                    tortuosidad_media=np.nan, tortuosidad_mediana=np.nan, n_ramas_tortuosidad=0)
    f, mapas, ramas, extremos, bifurcaciones = structure.vascular(m, prune_length=poda_px, calculate_thickness=False)
    tort = np.array([r["tortuosidad"] for r in ramas
                     if r["longitud_px"] >= LONGITUD_MIN_RAMA_PX and np.isfinite(r["tortuosidad"])])
    return dict(
        densidad_vascular=float(m.sum() / area_fov),
        longitud_esqueleto_px=float(f["longitud_esqueleto_px"]),
        longitud_por_area=float(f["longitud_esqueleto_px"] / area_fov * POR_AREA),
        n_bifurcaciones=int(f["n_bifurcaciones"]),
        n_extremos=int(f["n_extremos"]),
        n_ramas=int(f["n_ramas"]),
        bifurcaciones_por_area=float(f["n_bifurcaciones"] / area_fov * POR_AREA),
        extremos_por_area=float(f["n_extremos"] / area_fov * POR_AREA),
        calibre_medio_px=float(f["diametro_edt_eje_medio_px"]),
        calibre_mediano_px=float(f["diametro_edt_eje_mediana_px"]),
        tortuosidad_media=float(tort.mean()) if tort.size else np.nan,
        tortuosidad_mediana=float(np.median(tort)) if tort.size else np.nan,
        n_ramas_tortuosidad=int(tort.size),
    )


def comparar_estructura(pred, gt, fov, claves=("longitud_esqueleto_px", "n_bifurcaciones", "n_extremos",
                                                "tortuosidad_mediana", "calibre_mediano_px", "densidad_vascular")):
    """Descriptores de la predicción y de la referencia, con diferencia y error relativo.

    Devuelve dict plano: <clave>_pred, <clave>_gt, <clave>_dif (pred − gt), <clave>_err_rel.
    """
    dp, dg = descriptores_vasculares(pred, fov), descriptores_vasculares(gt, fov)
    salida = {}
    for k in claves:
        a, b = dp[k], dg[k]
        salida[f"{k}_pred"], salida[f"{k}_gt"] = a, b
        salida[f"{k}_dif"] = a - b
        salida[f"{k}_err_rel"] = (a - b) / b if b else np.nan
    return salida
