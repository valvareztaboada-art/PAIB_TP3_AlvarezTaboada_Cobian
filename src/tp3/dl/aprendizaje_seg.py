"""Entrenamiento, validación y ablaciones de segmentación."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader

from tp3 import datos, metricas, postproceso, registro, rutas, splits
from tp3.degradaciones import PARAMETROS
from . import unet
from .comun import REGISTRO_DL, escribir_json, fijar_semilla, guardar_torch, leer_json

REFERENCIA = "dl_seg_base"
SIN_SKIP = "dl_seg_sin_skip"
DEGRADADA = "dl_seg_aumento"
FAMILIAS = (REFERENCIA, SIN_SKIP, DEGRADADA)
SALIDA = rutas.RESULTADOS / "act5"


def zonas(pred, gt, fov):
    """Desglosa recuperación de vasos finos y desempeño cerca del borde vascular."""
    calibre = 2 * ndi.distance_transform_edt(gt)
    eje = skeletonize(gt)
    fino = eje & (calibre <= 3) & fov
    borde = (ndi.binary_dilation(gt, iterations=2) ^ ndi.binary_erosion(gt, iterations=2)) & fov
    return dict(sensibilidad_eje_fino=float(pred[fino].mean()) if fino.any() else np.nan,
                dice_borde=metricas.metricas_segmentacion(pred, gt, borde)["dice"] if borde.any() else np.nan)


def _pasada(m, cargador, dev, optim=None, scaler=None):
    m.train(optim is not None)
    acumulado = torch.zeros(3, device=dev)
    conteos = torch.zeros(2, device=dev)
    with torch.set_grad_enabled(optim is not None):
        for img, gt, fov in cargador:
            img, gt, fov = (a.to(dev) for a in (img, gt, fov))
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss, (num, den) = unet.perdida_y_conteos(m(img), gt, fov)
            if optim is not None:
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            acumulado += torch.stack((loss.detach() * len(img), num, den))
            conteos += torch.stack(((gt * fov).sum(), ((1 - gt) * fov).sum()))
    suma, num, den = acumulado.cpu().tolist()
    vaso, fondo = conteos.cpu().int().tolist()
    return suma / len(cargador.dataset), num / max(den, 1), dict(vaso=vaso, fondo=fondo)


def _grafico(hist, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, variable, etiqueta in zip(ejes, ("perdida", "dice"), ("BCE + Dice", "Dice a umbral 0,5")):
        for conjunto in ("train", "val"):
            ax.plot(hist.epoca, hist[f"{variable}_{conjunto}"], marker=".", label=conjunto)
        ax.set(xlabel="Época", ylabel=etiqueta)
        ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def corrida(nombre, ids, val, dev, epocas, lote, parches, tam, semilla, carpeta_estado):
    sal = SALIDA / nombre
    sal.mkdir(parents=True, exist_ok=True)
    rutas.MODELOS.mkdir(exist_ok=True)
    red = dict(canales=16, skips=nombre != SIN_SKIP)
    ajustes = dict(red=red, ids_train=ids, ids_val=val, epocas_max=epocas, lote=lote,
                   parches=parches, tam=tam, semilla=semilla, dispositivo=dev.type,
                   split=splits.leer_split()["hash"], protocolo=1)
    meta_path = rutas.MODELOS / f"{nombre}.json"
    if (rutas.MODELOS / f"{nombre}.pt").is_file() and meta_path.is_file():
        meta = leer_json(meta_path)
        if meta["ajustes"] == ajustes and (sal / "validacion.csv").is_file():
            registro.registrar(registro.filas_segmentacion(meta["registro"], pd.read_csv(
                sal / "validacion.csv").to_dict("records")), REGISTRO_DL)
            return meta
    fijar_semilla(semilla)
    tr = unet.Parches(ids, tam, parches, semilla, True, nombre == DEGRADADA)
    va = unet.Parches(val, tam, 16, semilla + 1, False)
    carg_val = DataLoader(va, batch_size=lote)
    modelo = unet.UNet(**red).to(dev)
    optim = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    estado_path = carpeta_estado / f"{nombre}.ckpt"
    hist, mejor, epoca_mejor, tiempo = [], float("inf"), 0, 0.
    if estado_path.exists():
        estado = torch.load(estado_path, map_location="cpu", weights_only=True)
        if estado["ajustes"] == ajustes:
            modelo.load_state_dict(estado["modelo"])
            optim.load_state_dict(estado["optim"])
            scaler.load_state_dict(estado["scaler"])
            hist, mejor, epoca_mejor, pesos, tiempo = (estado[k] for k in
                ("hist", "mejor", "epoca_mejor", "pesos", "tiempo"))
    for epoca in range(len(hist) + 1, epocas + 1):
        if len(hist) - epoca_mejor >= 4:
            break
        inicio = perf_counter()
        tr.epoca = epoca
        gen = torch.Generator().manual_seed(semilla + epoca)
        carg_train = DataLoader(tr, batch_size=lote, shuffle=True, generator=gen)
        lt, dt, nt = _pasada(modelo, carg_train, dev, optim, scaler)
        lv, dv, _ = _pasada(modelo, carg_val, dev)
        hist.append(dict(epoca=epoca, perdida_train=lt, dice_train=dt,
                         perdida_val=lv, dice_val=dv, n_train=nt))
        if lv < mejor:
            mejor, epoca_mejor = lv, epoca
            pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        tiempo += perf_counter() - inicio
        guardar_torch(dict(ajustes=ajustes, modelo=modelo.state_dict(), optim=optim.state_dict(),
                           scaler=scaler.state_dict(), hist=hist, mejor=mejor, epoca_mejor=epoca_mejor,
                           pesos=pesos, tiempo=tiempo), estado_path)
        if epoca==1 or epoca % 3 == 0:
            print(f"{nombre}: época {epoca}/{epocas}, pérdida val {lv:.4f}, Dice val {dv:.3f}", flush=True)
    historia = pd.DataFrame(hist)
    historia.to_csv(sal / "curvas.csv", index=False)
    _grafico(historia, sal / "curvas.png")
    modelo.load_state_dict(pesos)
    modelo.eval()
    img, gt, fov = zip(*(unet.retina(i) for i in val))
    paso = tam * 3 // 4
    probs, tiempos = [], []
    for x, f in zip(img, fov):
        inicio = perf_counter()
        probs.append(unet.predecir_mapa(modelo, x, f, tam=tam, paso=paso, lote=lote))
        tiempos.append(perf_counter() - inicio)
    umbral, curva = postproceso.elegir_umbral(probs, gt, fov)
    params, grilla = postproceso.elegir_limpieza(probs, gt, fov, umbral, min_objetos=(0, 30, 100))
    curva.to_csv(sal / "umbral.csv", index=False)
    grilla.to_csv(sal / "limpieza.csv", index=False)
    filas = []
    for clave, p, g, f, t in zip(val, probs, gt, fov, tiempos):
        pred = postproceso.postprocesar(p, f, **params)
        filas.append(dict(imagen_id=clave, grupo=datos.grupo_de(clave), tiempo_inferencia_s=t,
                          **metricas.metricas_segmentacion(pred, g, f), **zonas(pred, g, f)))
    pd.DataFrame(filas).to_csv(sal / "validacion.csv", index=False)
    cfg = registro.config(
        modelo=nombre, tarea="segmentacion", enfoque="Deep Learning", unidad_muestra="parche",
        conjunto_evaluado="validacion", clases=["fondo", "vaso"], n_por_clase_train=hist[epoca_mejor-1]["n_train"],
        arquitectura="U-Net de cuatro escalas, 16 canales base y BatchNorm",
        hiperparametros={**ajustes, "paso_inferencia": paso, "paciencia": 4},
        pesos_preentrenados="ninguno", n_parametros=sum(p.numel() for p in modelo.parameters()),
        tamano_parche=tam, augmentation=dict(giros=[0,90,180,270], reflejo=0.5,
            ganancia=[0.85,1.15], offset=[-0.06,0.06], degradaciones=PARAMETROS if nombre == DEGRADADA else {},
            prob_degradacion=0.5 if nombre == DEGRADADA else 0, fuerza_degradacion=[0.5,1]),
        perdida="BCE + Dice, dentro del FOV", ponderaciones_perdida={"BCE": 0.5, "Dice": 0.5},
        optimizador="Adam", learning_rate=1e-3, batch_size=lote, epocas_entrenadas=len(hist),
        epoca_seleccionada=epoca_mejor, umbral=umbral, postproceso=params,
        tratamiento_desbalance="50 % de centros de entrenamiento sobre vasos, FOV erosionado 3 px",
        tiempo_entrenamiento_s=tiempo, tiempo_inferencia_s=float(np.mean(tiempos)),
        observaciones="Época por pérdida de parches de validación. Umbral y limpieza en imágenes enteras.")
    meta = dict(nombre=nombre, red=red, tam=tam, paso=paso, postproceso=params,
                dice_val=float(np.mean([r["dice"] for r in filas])), registro=cfg, ajustes=ajustes)
    guardar_torch(pesos, rutas.MODELOS / f"{nombre}.pt")
    escribir_json(meta_path, meta)
    registro.registrar(registro.filas_segmentacion(cfg, filas), REGISTRO_DL)
    return meta


def entrenar(dev, epocas, lote, parches, tam, carpeta_estado):
    s = splits.leer_split()
    seg = s["segmentacion"]
    corridas = {n: seg["train"] for n in FAMILIAS}
    corridas.update({f"dl_seg_n{k}": ids for k, ids in s["eficiencia_datos"].items()
                     if len(ids) < len(seg["train"])})
    metas = [corrida(n, ids, seg["val"], dev, epocas, lote, parches, tam, s["semilla"],
                     carpeta_estado) for n, ids in corridas.items()]
    mejor = max(metas[:len(FAMILIAS)], key=lambda m: m["dice_val"])
    escribir_json(SALIDA / "seleccion.json", {"mejor": mejor["nombre"], "hash_split": s["hash"]})
    filas = []
    for m in metas:
        r = pd.read_csv(SALIDA / m["nombre"] / "validacion.csv")
        filas.append(dict(modelo=m["nombre"], imagenes=len(m["ajustes"]["ids_train"]),
                          **r[["dice","dice_borde","sensibilidad_eje_fino"]].mean().to_dict()))
    pd.DataFrame(filas).to_csv(SALIDA / "comparacion_validacion.csv", index=False)
