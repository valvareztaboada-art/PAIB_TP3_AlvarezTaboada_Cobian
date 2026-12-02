"""U-Net compacta, dataset de parches e inferencia con solapamiento."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from tp3 import preproceso
from tp3.degradaciones import PARAMETROS, degradar
from .comun import cargar_pesos


def bloque(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1, bias=False),
        nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
        nn.Conv2d(salida, salida, 3, padding=1, bias=False),
        nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, canales=16, skips=True):
        super().__init__()
        a, b, c, d = [canales * 2**i for i in range(4)]
        self.skips = skips
        self.bajada = nn.ModuleList([bloque(1, a), bloque(a, b), bloque(b, c)])
        self.puente = bloque(c, d)
        self.subida = nn.ModuleList([nn.ConvTranspose2d(x, y, 2, stride=2)
                                     for x, y in ((d, c), (c, b), (b, a))])
        # Mismo ancho y número de parámetros en la ablación. El segundo bloque
        # de canales recibe ceros cuando no hay conexiones desde el encoder.
        self.dec = nn.ModuleList([bloque(2*y, y) for y in (c, b, a)])
        self.salida = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        niveles = []
        for capa in self.bajada:
            x = capa(x)
            niveles.append(x)
            x = F.max_pool2d(x, 2)
        x = self.puente(x)
        for subir, capa, salto in zip(self.subida, self.dec, reversed(niveles)):
            x = subir(x)
            x = capa(torch.cat((x, salto if self.skips else torch.zeros_like(x)), dim=1))
        return self.salida(x)


@lru_cache(maxsize=36)
def retina(id_imagen):
    r = preproceso.cargar_preprocesada(id_imagen)
    return r["img"], r["gt"], r["fov"]


class Parches(Dataset):
    def __init__(self, ids, tam, por_imagen, semilla, entrenamiento, degradaciones=False):
        self.ids = list(ids)
        self.tam = tam
        self.por_imagen = por_imagen
        self.semilla = semilla
        self.entrenamiento = entrenamiento
        self.degradaciones = degradaciones
        self.epoca = 0
        self.centros = {}
        for clave in self.ids:
            _, gt, fov = retina(clave)
            interior = preproceso.erosionar_fov(fov, 3)
            todos = np.flatnonzero(interior)
            vasos = np.flatnonzero(interior & gt)
            self.centros[clave] = (todos, vasos if vasos.size else todos)

    def __len__(self):
        return len(self.ids) * self.por_imagen

    def __getitem__(self, indice):
        clave = self.ids[indice // self.por_imagen]
        numero = self.ids.index(clave)
        local = indice % self.por_imagen
        rng = np.random.default_rng([self.semilla, self.epoca, numero, local])
        img, gt, fov = retina(clave)
        opciones = self.centros[clave][int(self.entrenamiento and local % 2 == 0)]
        y, x = np.unravel_index(rng.choice(opciones), img.shape)
        y = np.clip(y - self.tam // 2, 0, img.shape[0] - self.tam)
        x = np.clip(x - self.tam // 2, 0, img.shape[1] - self.tam)
        recorte = np.s_[y:y+self.tam, x:x+self.tam]
        muestras = [img[recorte], gt[recorte], fov[recorte]]
        if self.entrenamiento:
            giro = rng.integers(4)
            muestras = [np.rot90(a, giro) for a in muestras]
            if rng.random() < 0.5:
                muestras = [np.fliplr(a) for a in muestras]
            muestras[0] = np.clip(muestras[0] * rng.uniform(0.85, 1.15)
                                  + rng.uniform(-0.06, 0.06), 0, 1)
            if self.degradaciones and rng.random() < 0.5:
                tipo = rng.choice(list(PARAMETROS))
                muestras[0] = degradar(muestras[0], tipo, rng, fuerza=rng.uniform(0.5, 1.0))
        return tuple(torch.from_numpy(np.array(a[None], dtype=np.float32, order="C", copy=True))
                     for a in muestras)


def perdida_y_conteos(logits, gt, fov):
    logits, gt, fov = logits.float(), gt.float(), fov.float()
    bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * fov).sum() / fov.sum().clamp_min(1)
    p = logits.sigmoid() * fov
    g = gt * fov
    dice_blando = (2 * (p * g).sum() + 1) / (p.sum() + g.sum() + 1)
    pred = (logits.detach() >= 0) * fov
    return 0.5 * bce + 0.5 * (1 - dice_blando), (2 * (pred * g).sum(), pred.sum() + g.sum())


def _inicios(n, tam, paso):
    return list(range(0, n - tam, paso)) + [n - tam]


@torch.inference_mode()
def predecir_mapa(modelo, img, fov, tam=128, paso=96, lote=24):
    """Combina probabilidades con una ventana Hann de peso mínimo positivo."""
    h, w = img.shape
    pad = ((0, max(0, tam-h)), (0, max(0, tam-w)))
    img = np.pad(img, pad, mode="edge")
    posiciones = [(y, x) for y in _inicios(img.shape[0], tam, paso)
                   for x in _inicios(img.shape[1], tam, paso)]
    eje = np.hanning(tam)
    pesos = np.maximum(np.outer(eje, eje), 0.05).astype(np.float32)
    salida, suma = np.zeros_like(img, dtype=np.float32), np.zeros_like(img, dtype=np.float32)
    dev = next(modelo.parameters()).device
    for inicio in range(0, len(posiciones), lote):
        grupo = posiciones[inicio:inicio+lote]
        recortes = np.stack([img[y:y+tam, x:x+tam] for y, x in grupo])
        p = modelo(torch.from_numpy(recortes[:, None]).to(dev)).sigmoid().cpu().numpy()[:, 0]
        for (y, x), pred in zip(grupo, p):
            salida[y:y+tam, x:x+tam] += pred * pesos
            suma[y:y+tam, x:x+tam] += pesos
    return (salida / suma)[:h, :w] * fov


def cargar(nombre, dev):
    return cargar_pesos(nombre, lambda m: UNet(**m["red"]), dev)
