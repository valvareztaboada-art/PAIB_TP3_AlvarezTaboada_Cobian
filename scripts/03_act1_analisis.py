"""Act. 1: mediciones para elegir canal y factor de submuestreo.

Escribe en resultados/act1/:
    contraste_canales.csv    CNR vaso/fondo por imagen y canal
    calibre_por_imagen.csv   percentiles del diámetro de los vasos (px nativos)
    calibre_histograma.csv   histograma de diámetros por grupo
    submuestreo.csv          conservación del gold standard por factor y umbral

Uso: pixi run act1-analisis   (unos minutos: trabaja a resolución nativa)
"""
import _path  # noqa: F401

import time

import numpy as np
import pandas as pd

from tp3 import datos, exploracion as ex, rutas

FACTORES = (1, 2, 3, 4)
UMBRALES = (0.5, 0.3)
SALIDA = rutas.RESULTADOS / "act1"
SALIDA.mkdir(parents=True, exist_ok=True)

contraste, calibre, submuestreo, histos = [], [], [], {}
bins = np.arange(0, 41, 1.0)
t0 = time.time()
ids = datos.listar_ids()
for n, i in enumerate(ids, 1):
    rgb, gt, fov = datos.cargar(i)
    gt &= fov
    g = datos.grupo_de(i)
    for fila in ex.contraste_canales(rgb, gt, fov):
        contraste.append(dict(imagen_id=i, grupo=g, **fila))
    esq, diam = ex.calibres(gt)
    q = np.percentile(diam, [5, 10, 25, 50, 75, 95])
    calibre.append(
        dict(
            imagen_id=i, grupo=g, n_pixeles_esqueleto=int(esq.sum()),
            **{f"p{p}": float(v) for p, v in zip((5, 10, 25, 50, 75, 95), q)},
            diametro_medio=float(diam.mean()),
            **{f"fraccion_{e}": float(np.mean(ex._clase_calibre(diam) == k))
               for k, e in enumerate(ex.ETIQUETAS_CALIBRE)},
        )
    )
    histos[g] = histos.get(g, 0) + np.histogram(np.clip(diam, 0, 40), bins)[0]
    for f in FACTORES:
        for u in UMBRALES if f > 1 else UMBRALES[:1]:
            submuestreo.append(dict(imagen_id=i, grupo=g, **ex.efecto_submuestreo(gt, fov, esq, diam, f, u)))
    print(f"[{n:2d}/{len(ids)}] {i:6s} mediana calibre {q[3]:.1f} px  ({time.time() - t0:.0f} s)", flush=True)

pd.DataFrame(contraste).to_csv(SALIDA / "contraste_canales.csv", index=False)
pd.DataFrame(calibre).to_csv(SALIDA / "calibre_por_imagen.csv", index=False)
pd.DataFrame(submuestreo).to_csv(SALIDA / "submuestreo.csv", index=False)
h = pd.DataFrame({"diametro_desde_px": bins[:-1], "diametro_hasta_px": bins[1:], **{g: v for g, v in histos.items()}})
h.to_csv(SALIDA / "calibre_histograma.csv", index=False)

c = pd.DataFrame(contraste)
print("\nCNR vaso/fondo por canal (media ± desvío entre imágenes):")
print(c.groupby("canal")["cnr"].agg(["mean", "std"]).round(2).sort_values("mean", ascending=False))
s = pd.DataFrame(submuestreo)
cols = ["retencion_longitud"] + [f"retencion_{e}" for e in ex.ETIQUETAS_CALIBRE] + ["componentes_relativos", "fraccion_vaso_fov"]
print("\nConservación del gold standard al submuestrear (media entre imágenes):")
print(s.groupby(["factor", "umbral_gt"])[cols].mean().round(3).to_string())
print(f"\nCSV en {SALIDA}  ({time.time() - t0:.0f} s)")
