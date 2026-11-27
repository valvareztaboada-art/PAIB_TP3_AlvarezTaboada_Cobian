"""Deja los datos listos con un solo comando.

    1. HRF: descarga del sitio oficial lo que falte y verifica cada archivo
       contra los hashes de data/manifest.csv.
    2. Imágenes preprocesadas según config/preproceso.json en data/procesado/
       (sólo las que falten o correspondan a otra configuración).

Uso: pixi run datos   (la primera vez descarga ~76 MB y tarda unos minutos;
                       después sólo verifica, en segundos)
"""
import _path  # noqa: F401

import importlib

from tp3 import descarga

print("== 1. Base HRF")
descarga.asegurar_hrf()

print("\n== 2. Imágenes preprocesadas")
importlib.import_module("04_preprocesar").generar(forzar=False)

print("\nListo. Siguiente: pixi run widget")
