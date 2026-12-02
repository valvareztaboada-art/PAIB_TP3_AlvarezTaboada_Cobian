"""Clasificación por retina completa y mapas de activación."""
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from tp3 import datos, preproceso
from .comun import cargar_pesos
from .unet import bloque

FAMILIAS = ("chica", "resnet18")
RESOLUCION = 384


class CNNChica(nn.Module):
    def __init__(self):
        super().__init__()
        self.temprana = bloque(1, 16)
        self.media = bloque(16, 32)
        self.profunda = bloque(32, 64)
        self.reducir = nn.MaxPool2d(2)
        self.inicio = nn.AvgPool2d(2)
        self.sal = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(0.25),
                                 nn.Linear(256, len(datos.CLASES)))

    def forward(self, x):
        x = self.reducir(self.temprana(self.inicio(x)))
        x = self.reducir(self.media(x))
        return self.sal(self.profunda(x))


def construir(familia, inicializar=False):
    if familia == "chica":
        return CNNChica()
    if familia != "resnet18":
        raise ValueError(familia)
    pesos = ResNet18_Weights.IMAGENET1K_V1 if inicializar else None
    modelo = resnet18(weights=pesos)
    for parametro in modelo.parameters():
        parametro.requires_grad_(False)
    for parametro in modelo.layer4.parameters():
        parametro.requires_grad_(True)
    modelo.fc = nn.Linear(modelo.fc.in_features, len(datos.CLASES))
    return modelo


def preparar(img, fov, tam=RESOLUCION):
    """Recorta al rectángulo del FOV, conserva aspecto y agrega bandas."""
    y, x = np.where(fov)
    recorte = img[y.min():y.max()+1, x.min():x.max()+1]
    mascara = fov[y.min():y.max()+1, x.min():x.max()+1]
    h, w = recorte.shape
    ancho, alto = max(1, round(w*tam/max(h,w))), max(1, round(h*tam/max(h,w)))
    red = cv2.resize(np.where(mascara, recorte, 0.5), (ancho, alto), interpolation=cv2.INTER_AREA)
    salida = np.full((tam,tam), 0.5, dtype=np.float32)
    dy, dx = (tam-alto)//2, (tam-ancho)//2
    salida[dy:dy+alto, dx:dx+ancho] = red
    return salida


@lru_cache(maxsize=64)
def imagen(clave, tam):
    r = preproceso.cargar_preprocesada(clave)
    return preparar(r["img"], r["fov"], tam)


def tensor(img, familia):
    a = torch.from_numpy(np.ascontiguousarray(img[None], dtype=np.float32))
    if familia == "resnet18":
        a = (a.expand(3, -1, -1) - torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        return a / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (a - 0.5) / 0.25


@torch.inference_mode()
def predecir(m, meta, img, fov, mapas=False):
    imagen_red = preparar(img, fov, meta["resolucion"])
    familia = meta["familia"]
    x = tensor(imagen_red, familia)[None].to(next(m.parameters()).device)
    salidas, hooks = {}, []
    if mapas:
        capas = (m.temprana, m.media) if familia == "chica" else (m.relu, m.layer2)
        for nombre, capa in zip(("temprana", "intermedia"), capas):
            def guardar(modulo, entradas, salida, nombre=nombre):
                salidas[nombre] = salida[0, :8].detach().float().cpu().numpy()
            hooks.append(capa.register_forward_hook(guardar))
    try:
        p = m(x).softmax(1)[0].cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    return p, imagen_red, salidas


def cargar(familia, dev):
    return cargar_pesos(f"dl_clf_{familia}", lambda m: construir(m["familia"]), dev)
