"""Semillas, dispositivos y archivos compartidos por los modelos PyTorch."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from tp3 import rutas

REGISTRO_DL = rutas.RESULTADOS / "act56_registro.csv"


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dispositivo(nombre="auto"):
    if nombre == "auto":
        nombre = "cuda" if torch.cuda.is_available() else "cpu"
    if nombre == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA está deshabilitada o no disponible para esta instalación de PyTorch.")
    if nombre == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return torch.device(nombre)


def escribir_json(ruta, datos):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(datos, indent=2, ensure_ascii=False,
                                  default=lambda x: x.item()), encoding="utf-8")
    temporal.replace(ruta)


def leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def guardar_torch(objeto, ruta):
    temporal = ruta.with_suffix(".tmp")
    torch.save(objeto, temporal)
    temporal.replace(ruta)


def cargar_pesos(nombre, crear, dev):
    meta = leer_json(rutas.MODELOS / f"{nombre}.json")
    modelo = crear(meta)
    ruta = rutas.MODELOS / f"{nombre}.pt"
    modelo.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    return modelo.to(dev).eval(), meta
