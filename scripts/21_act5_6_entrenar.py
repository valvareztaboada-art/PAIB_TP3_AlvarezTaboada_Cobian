"""Entrena las variantes en desarrollo y exporta una copia de los resultados."""
import _path  # noqa: F401

import argparse
from importlib.metadata import version
import platform
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

from tp3 import rutas
from tp3.dl import aprendizaje_clf, aprendizaje_seg
from tp3.dl.comun import REGISTRO_DL, dispositivo, escribir_json


def empaquetar(ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    archivos = list(rutas.MODELOS.glob("dl_*.pt")) + list(rutas.MODELOS.glob("dl_*.json"))
    for act in ("act5", "act6"):
        archivos.extend(x for x in (rutas.RESULTADOS / act).rglob("*") if x.is_file())
    if REGISTRO_DL.is_file():
        archivos.append(REGISTRO_DL)
    with ZipFile(ruta, "w", ZIP_DEFLATED) as z:
        for archivo in archivos:
            z.write(archivo, archivo.relative_to(rutas.RAIZ))
    print(f"Resultados de entrenamiento: {ruta}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dispositivo", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--estado", type=Path, default=rutas.PROCESADO / "estado_dl")
    p.add_argument("--exportar", type=Path, default=rutas.RAIZ / "TP3_resultados_Colab.zip")
    p.add_argument("--epocas-unet", type=int, default=16)
    p.add_argument("--epocas-cnn", type=int, default=12)
    p.add_argument("--lote-unet", type=int, default=16)
    p.add_argument("--lote-cnn", type=int, default=8)
    p.add_argument("--parches", type=int, default=24)
    p.add_argument("--solo", choices=("act5", "act6"))
    a = p.parse_args()
    if min(a.epocas_unet, a.epocas_cnn, a.lote_unet, a.lote_cnn, a.parches) <= 0:
        p.error("Las épocas, lotes y parches deben ser positivos.")
    a.estado.mkdir(parents=True, exist_ok=True)
    dev = dispositivo(a.dispositivo)
    print(f"Dispositivo de entrenamiento: {dev}", flush=True)
    if a.solo != "act6":
        aprendizaje_seg.entrenar(dev, a.epocas_unet, a.lote_unet, a.parches, 128, a.estado)
    if a.solo != "act5":
        aprendizaje_clf.entrenar(dev, a.epocas_cnn, a.lote_cnn, 384, a.estado)
    paquetes = ("torch", "torchvision", "numpy", "scipy", "scikit-image", "scikit-learn", "pandas")
    escribir_json(rutas.RESULTADOS / "act5" / "entorno.json",
                  dict(python=platform.python_version(), paquetes={p: version(p) for p in paquetes},
                       dispositivo=str(dev)))
    empaquetar(a.exportar)
