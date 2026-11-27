"""Act. 3: features y muestras de píxeles de las imágenes de desarrollo (train + val).

Para cada imagen calcula el stack de 41 feature maps y guarda una muestra
balanceada (entrenamiento) y una natural (evaluación) en data/procesado/f2/act3/.
Las imágenes de test no se tocan. Saltea las muestras que ya estén vigentes.

Uso: pixi run act3-muestras   (~3 min en 4 procesos; no versionado, regenerable)
"""
import _path  # noqa: F401

import time

from joblib import Parallel, delayed

from tp3 import preproceso as pp, splits
from tp3.ml import muestreo

cfg = pp.leer_config()
s = splits.leer_split()
ids = s["segmentacion"]["train"] + s["segmentacion"]["val"]
faltan = [i for i in ids if not muestreo.muestra_vigente(i, cfg)]
print(f"{len(ids)} imágenes de desarrollo; {len(faltan)} por calcular "
      f"(huella {muestreo.huella(cfg['parametros'])}, parámetros {muestreo.PARAMETROS})")
t0 = time.time()
Parallel(n_jobs=4, verbose=5)(delayed(muestreo.guardar_muestra)(i, cfg) for i in faltan)
print(f"Listo en {time.time() - t0:.0f} s -> {muestreo.carpeta(cfg['parametros'])}")
