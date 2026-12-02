"""Validación cruzada por imagen con cronograma fijado antes de evaluar."""
from collections import Counter
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from tp3 import datos, metricas, registro, rutas, splits
from . import cnn
from .comun import REGISTRO_DL, escribir_json, fijar_semilla, guardar_torch

SALIDA = rutas.RESULTADOS / "act6"


class Retinas(Dataset):
    def __init__(self, ids, familia, tam, semilla, train):
        self.ids = ids
        self.familia, self.tam, self.semilla = familia, tam, semilla
        self.train, self.epoca = train, 0
        for clave in ids:
            cnn.imagen(clave, tam)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        clave = self.ids[i]
        img = cnn.imagen(clave, self.tam)
        if self.train:
            rng = np.random.default_rng([self.semilla, self.epoca, i])
            if rng.random() < 0.5:
                img = np.fliplr(img)
            img = np.clip(img * rng.uniform(0.9, 1.1) + rng.uniform(-0.04, 0.04), 0, 1)
        return cnn.tensor(img, self.familia), datos.CLASES.index(datos.grupo_de(clave)), clave


def _pasada(m, loader, dev, familia, optim=None):
    m.train(optim is not None)
    if optim is not None and familia == "resnet18":
        for capa in m.modules():
            if isinstance(capa, nn.BatchNorm2d):
                capa.eval()
    perdida = 0.
    filas = []
    with torch.set_grad_enabled(optim is not None):
        for x, y, ids in loader:
            x, y = x.to(dev), y.to(dev)
            t = perf_counter()
            logits = m(x)
            loss = nn.functional.cross_entropy(logits, y)
            if optim is not None:
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            p = logits.detach().softmax(1).cpu().numpy()
            segundos = (perf_counter() - t) / len(ids)
            perdida += loss.item() * len(ids)
            for clave, q in zip(ids, p):
                filas.append(dict(imagen_id=clave, grupo=datos.grupo_de(clave),
                                  prediccion=datos.CLASES[int(q.argmax())],
                                  probabilidades=dict(zip(datos.CLASES, map(float,q))),
                                  tiempo_inferencia_s=segundos))
    med = metricas.metricas_clasificacion([x["grupo"] for x in filas], [x["prediccion"] for x in filas])
    return perdida / len(loader.dataset), med, filas


def _config(nombre, modelo, ids, val, epocas, lote, tam, semilla, fold, segundos, dev):
    es_pre = nombre == "resnet18"
    lr = 0.0003 if es_pre else 0.001
    return registro.config(
        modelo=f"dl_clf_{nombre}", tarea="clasificacion", enfoque="Deep Learning", unidad_muestra="imagen",
        conjunto_evaluado="desarrollo completo" if fold == "final" else "validacion cruzada",
        clases=list(datos.CLASES), semilla=semilla,
        n_por_clase_train=dict(Counter(map(datos.grupo_de, ids))),
        n_por_clase_val=dict(Counter(map(datos.grupo_de, val))),
        hiperparametros=dict(fold=fold, ids_train=ids, ids_val=val, resolucion=tam,
                            entrenable="layer4 y fc, BatchNorm en eval" if es_pre else "toda la red",
                            dispositivo=dev.type, weight_decay=0.0001),
        arquitectura="ResNet18" if es_pre else "CNN de 3 bloques, 16/32/64 canales",
        pesos_preentrenados="ImageNet1K V1" if es_pre else "ninguno",
        n_parametros=sum(p.numel() for p in modelo.parameters()), augmentation=dict(reflejo=0.5,
            ganancia=[0.9,1.1], offset=[-0.04,0.04]), perdida="entropía cruzada", optimizador="AdamW",
        learning_rate=lr, epocas_entrenadas=epocas, epoca_seleccionada=epocas, batch_size=lote,
        tratamiento_desbalance="clases estratificadas por imagen",
        tiempo_entrenamiento_s=segundos, observaciones="Época prefijada para comparar ambos métodos en los mismos folds.")


def _figura_curvas(hist):
    fig, ejes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, met, etiqueta in zip(ejes, ("perdida", "bal"), ("Entropía cruzada", "Accuracy balanceada")):
        for nombre, d in hist.groupby("familia"):
            d = d.groupby("epoca").mean(numeric_only=True)
            for part, estilo in (("train", "-"), ("val", "--")):
                ax.plot(d.index, d[f"{met}_{part}"], estilo, label=f"{nombre} {part}")
        ax.set(xlabel="Época", ylabel=etiqueta)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "curvas.png", dpi=150)
    plt.close(fig)


def corrida(nombre, ids, val, fold, dev, epocas, lote, tam, semilla, carpeta_estado):
    ruta = carpeta_estado / f"clf_{nombre}_{fold}.ckpt"
    ajustes = (ids, val, epocas, lote, tam, semilla, dev.type, 1)
    if ruta.is_file():
        guardado = torch.load(ruta, map_location="cpu", weights_only=True)
        if guardado["ajustes"] == ajustes:
            return guardado
    fijar_semilla(semilla)
    m = cnn.construir(nombre, inicializar=True).to(dev)
    cfg = _config(nombre, m, ids, val, epocas, lote, tam, semilla, fold, 0, dev)
    optim = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),
                              lr=cfg["learning_rate"], weight_decay=0.0001)
    dtr = Retinas(ids, nombre, tam, semilla, True)
    dva = DataLoader(Retinas(val, nombre, tam, semilla, False), batch_size=lote) if val else None
    historia = []
    inicio = perf_counter()
    for epoca in range(1, epocas+1):
        dtr.epoca = epoca
        gen = torch.Generator().manual_seed(semilla+epoca)
        tr = DataLoader(dtr, batch_size=lote, shuffle=True, generator=gen)
        lt, mt, _ = _pasada(m, tr, dev, nombre, optim)
        if dva is not None:
            lv, mv, filas = _pasada(m, dva, dev, nombre)
            historia.append(dict(familia=nombre, fold=fold, epoca=epoca, perdida_train=lt,
                                 perdida_val=lv, bal_train=mt["accuracy_balanceada"],
                                 bal_val=mv["accuracy_balanceada"]))
    cfg["tiempo_entrenamiento_s"] = perf_counter() - inicio
    salida = dict(ajustes=ajustes, cfg=cfg, historia=historia,
                  pesos={k:v.cpu() for k,v in m.state_dict().items()} if not val else None)
    if val:
        # Sólo tipos Python en el archivo de reanudación.
        for f in filas:
            f["fold"] = fold
        salida["filas"] = filas
    guardar_torch(salida, ruta)
    print(f"CNN {nombre} · fold {fold} listo", flush=True)
    return salida


def entrenar(dev, epocas, lote, tam, carpeta_estado):
    s = splits.leer_split()
    SALIDA.mkdir(parents=True, exist_ok=True)
    rutas.MODELOS.mkdir(exist_ok=True)
    folds, resumen, oof, historia = [], [], [], []
    for nombre in cnn.FAMILIAS:
        todas, bal = [], []
        for k, val in enumerate(s["folds"]):
            tr = [i for j, f in enumerate(s["folds"]) if j != k for i in f]
            r = corrida(nombre, tr, val, k, dev, epocas, lote, tam, s["semilla"]+k, carpeta_estado)
            filas = r["filas"]
            met = metricas.metricas_clasificacion([x["grupo"] for x in filas], [x["prediccion"] for x in filas])
            bal.append(met["accuracy_balanceada"])
            folds.append(dict(familia=nombre, fold=k, accuracy=met["accuracy"],
                              accuracy_balanceada=bal[-1], f1_macro=met["f1_macro"],
                              tiempo_corrida_s=r["cfg"]["tiempo_entrenamiento_s"]))
            todas.extend(filas)
            historia.extend(r["historia"])
            registro.registrar(registro.filas_clasificacion(r["cfg"], met, filas), REGISTRO_DL)
        met_oof = metricas.metricas_clasificacion([x["grupo"] for x in todas], [x["prediccion"] for x in todas])
        escribir_json(SALIDA / f"{nombre}_oof.json", met_oof)
        oof.extend(dict(familia=nombre, **f) for f in todas)
        resumen.append(dict(familia=nombre, bal_fold_media=float(np.mean(bal)),
                            bal_fold_desvio=float(np.std(bal,ddof=1)), **met_oof))
        desarrollo = s["clasificacion"]["desarrollo"]
        final = corrida(nombre, desarrollo, [], "final", dev, epocas, lote, tam, s["semilla"], carpeta_estado)
        guardar_torch(final["pesos"], rutas.MODELOS / f"dl_clf_{nombre}.pt")
        escribir_json(rutas.MODELOS / f"dl_clf_{nombre}.json",
                      dict(familia=nombre, resolucion=tam, registro=final["cfg"]))
    mejor = max(resumen, key=lambda r: r["bal_fold_media"])["familia"]
    escribir_json(SALIDA / "seleccion.json", dict(mejor=mejor, hash_split=s["hash"], comparacion=resumen))
    pd.DataFrame(oof).to_csv(SALIDA / "predicciones_oof.csv", index=False)
    pd.DataFrame(folds).to_csv(SALIDA / "por_fold.csv", index=False)
    hist = pd.DataFrame(historia)
    hist.to_csv(SALIDA / "curvas.csv", index=False)
    _figura_curvas(hist)
