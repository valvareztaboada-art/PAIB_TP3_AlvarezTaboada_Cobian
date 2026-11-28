"""Act. 4 (preparación): propone la fóvea y escribe config/landmarks.csv.

Disco óptico: el de los expertos de HRF. Fóvea: propuesta automática. Ambos se revisan
después en el widget (Datos › Disco óptico y fóvea), que marca cada imagen revisada.
No pisa las imágenes ya revisadas salvo con --forzar.

Uso: pixi run landmarks            (~1 min)
     pixi run landmarks --forzar   (vuelve a proponer todo, también lo revisado)
"""
import _path  # noqa: F401

import sys

import numpy as np
import pandas as pd

from tp3 import landmarks, rutas

nuevas = landmarks.generar_propuestas(progreso=lambda i: print(f"  {i}", end="", flush=True))
print()
if rutas.LANDMARKS.exists() and "--forzar" not in sys.argv:
    previas = landmarks.leer().set_index("imagen_id")
    nuevas = nuevas.set_index("imagen_id")
    revisadas = previas.index[previas.revisado]
    nuevas.loc[revisadas] = previas.loc[revisadas, nuevas.columns]
    nuevas = nuevas.reset_index()
    print(f"Se conservan {len(revisadas)} imágenes ya revisadas.")
landmarks.guardar(nuevas)
d = np.hypot(nuevas.fovea_fila - nuevas.disco_fila, nuevas.fovea_col - nuevas.disco_col) / nuevas.disco_diam
print(f"{rutas.LANDMARKS}: {len(nuevas)} imágenes, {int(nuevas.revisado.sum())} revisadas")
print(f"Distancia disco-fóvea en diámetros de disco: mediana {d.median():.2f} (rango {d.min():.2f}-{d.max():.2f}); "
      f"sin propuesta: {int(d.isna().sum())}")
