"""Líneas de base sin aprendizaje, evaluadas en validación (nunca en test).

    todo_fondo   predice fondo en todo el FOV: accuracy ~90 % con Dice 0
                 -> por qué la accuracy no sirve con este desbalance
    frangi       filtro de vasos del TP2 (Hessiana multiescala), respuesta
                 normalizada por imagen; umbral y limpieza elegidos en las
                 imágenes de entrenamiento -> piso que deben superar los modelos

Escribe filas en resultados/resultados_tp3.csv y, en resultados/lineas_base/,
la curva Dice-umbral y la grilla de limpieza usadas para elegir.

Uso: pixi run lineas-base   (~2 min)
"""
import _path  # noqa: F401

import time

import numpy as np
import pandas as pd
from skimage.filters import frangi

from tp3 import datos, descriptores, metricas as me, postproceso as po, preproceso as pp, registro, rutas, splits

SALIDA = rutas.RESULTADOS / "lineas_base"
SALIDA.mkdir(parents=True, exist_ok=True)
SIGMAS = (1, 2, 3)  # px a ×2: cubre vasos de ~2 a ~10 px de diámetro (calibre medido en Act. 1)

s = splits.leer_split()
train, val = s["segmentacion"]["train"], s["segmentacion"]["val"]


def respuesta_frangi(img, fov):
    """Frangi para vasos oscuros sobre el verde normalizado; reescalada a [0, 1] con su percentil 99,5 en el FOV."""
    r = frangi(img, sigmas=SIGMAS, black_ridges=True, mode="reflect")
    r[~fov] = 0
    return np.clip(r / np.percentile(r[fov], 99.5), 0, 1)


def evaluar(nombre, mascaras, imagenes, cfg_extra, tiempo_inf):
    por_imagen = []
    for i in imagenes:
        r = pp.cargar_preprocesada(i)
        m = me.metricas_segmentacion(mascaras[i], r["gt"], r["fov"])
        if mascaras[i].any():
            m.update(descriptores.comparar_estructura(mascaras[i], r["gt"], r["fov"]))
        if i in probs:
            m.update(me.metricas_umbral_libre(probs[i], r["gt"], r["fov"]))
        por_imagen.append(dict(imagen_id=i, grupo=datos.grupo_de(i), **m))
    cfg = registro.config(
        tarea="segmentacion", enfoque="referencia sin aprendizaje", unidad_muestra="pixel",
        conjunto_evaluado="val", clases=["fondo", "vaso"], tiempo_inferencia_s=round(tiempo_inf, 2),
        **cfg_extra,
    )
    registro.registrar(registro.filas_segmentacion(cfg, por_imagen))
    t = me.resumir(por_imagen)
    fila = t[t.grupo == "todas"].iloc[0]
    print(f"{nombre:12s} Dice {fila.dice_media:.3f} ± {fila.dice_desvio:.3f}   "
          f"Se {fila.sensibilidad_media:.3f}   Sp {fila.especificidad_media:.3f}   Acc {fila.accuracy_media:.3f}")
    return por_imagen


probs = {}
t0 = time.time()
# 1. Todo fondo
fondo = {i: np.zeros_like(pp.cargar_preprocesada(i)["gt"]) for i in val}
evaluar("todo fondo", fondo, val, dict(
    modelo="todo fondo", observaciones="Predice fondo en todo el FOV: muestra que la accuracy no mide la detección de vasos."), 0)

# 2. Frangi: elegir umbral y limpieza en train, evaluar en val
t = time.time()
for i in train + val:
    r = pp.cargar_preprocesada(i)
    probs[i] = respuesta_frangi(r["img"], r["fov"])
t_frangi = (time.time() - t) / len(train + val)
gts = {i: pp.cargar_preprocesada(i)["gt"] for i in train}
fovs = {i: pp.cargar_preprocesada(i)["fov"] for i in train + val}
umbral, curva = po.elegir_umbral([probs[i] for i in train], [gts[i] for i in train], [fovs[i] for i in train])
params, grilla = po.elegir_limpieza([probs[i] for i in train], [gts[i] for i in train],
                                    [fovs[i] for i in train], umbral)
curva.to_csv(SALIDA / "frangi_curva_umbral_train.csv", index=False)
grilla.to_csv(SALIDA / "frangi_grilla_limpieza_train.csv", index=False)
mascaras = {i: po.postprocesar(probs[i], fovs[i], **params) for i in val}
evaluar("frangi", mascaras, val, dict(
    modelo="Frangi (Hessiana multiescala, TP2)", hiperparametros=dict(sigmas=list(SIGMAS), black_ridges=True,
                                                                      normalizacion="percentil 99,5 en el FOV"),
    umbral=params["umbral"], postproceso=params, features=["canal verde preprocesado"],
    observaciones=f"Sin aprendizaje. Umbral y limpieza elegidos en las {len(train)} imágenes de entrenamiento "
                  "(máximo Dice medio); evaluado en validación."), t_frangi)
print(f"\nFrangi: umbral {params['umbral']:.3f}, apertura {params['apertura']}, cierre {params['cierre']}, "
      f"objeto mínimo {params['min_objeto']} px (elegidos en train)")
print(f"Filas agregadas a {rutas.CSV_RESULTADOS}  ({time.time() - t0:.0f} s)")
