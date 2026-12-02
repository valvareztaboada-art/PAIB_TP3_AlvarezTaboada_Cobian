"""Completa la comparación del TP3 con los pesos entrenados y resultados de Colab."""
import _path  # noqa: F401

import argparse

import matplotlib

matplotlib.use("Agg")

from tp3.dl.comun import dispositivo
from tp3.evaluacion_final import ejecutar

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dispositivo", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--preparar-rf", action="store_true", help="Usa únicamente entrenamiento y validación.")
    a = p.parse_args()
    ejecutar(dispositivo(a.dispositivo), solo_preparar=a.preparar_rf)
