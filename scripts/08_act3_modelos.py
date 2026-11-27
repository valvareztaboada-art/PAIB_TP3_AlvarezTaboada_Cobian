"""Act. 3: k-NN, SVM y Random Forest para segmentar vasos, con el split por imagen.

1. Entrena cada configuración de la grilla con la muestra balanceada de las 28
   imágenes de entrenamiento y la compara con AUC-PR sobre la muestra natural de
   las 8 de validación (no depende del umbral) -> resultados/act3/grilla_hiperparametros.csv
2. Con la mejor configuración de cada familia calcula el mapa de probabilidad de
   las 8 imágenes de validación completas, elige umbral y limpieza morfológica en
   validación y mide Dice, IoU, Se, Sp y estructura por imagen.
3. Registra cada mejor modelo en resultados/resultados_tp3.csv y lo guarda en
   modelos/ml_seg_<familia>.joblib + .json (para el widget y la Act. 7).

Uso: pixi run act3-modelos                  (~25 min; los mapas quedan en data/procesado/f2/act3/mapas/)
     pixi run act3-modelos --reusar-mapas   (sólo el paso 3, con los modelos y mapas ya guardados)
"""
import _path  # noqa: F401

import json
import sys
import time

import numpy as np
import pandas as pd

from tp3 import datos, descriptores, metricas as me, postproceso as po, preproceso as pp, registro, rutas, splits
from tp3.ml import features, muestreo, segmentacion as sg

SALIDA = rutas.RESULTADOS / "act3"
SALIDA.mkdir(parents=True, exist_ok=True)
cfg = pp.leer_config()
s = splits.leer_split()
train, val = s["segmentacion"]["train"], s["segmentacion"]["val"]
MAPAS = muestreo.carpeta(cfg["parametros"]) / "mapas"
REUSAR = "--reusar-mapas" in sys.argv

Xv, yv, _, nombres = muestreo.cargar_muestras(val, "nat", cfg)
print(f"Validación (muestra natural): {len(yv)} píxeles, {yv.mean():.1%} vaso")

# ---------------------------------------------------------------- 1. grilla
filas, mejores = [], {}
for fam, grilla in ({} if REUSAR else sg.GRILLAS).items():
    Xt, yt, _, _ = muestreo.cargar_muestras(train, "bal", cfg, n_max_por_imagen=sg.N_POR_IMAGEN[fam], semilla=1)
    print(f"\n== {sg.NOMBRES[fam]}: {len(yt)} píxeles de entrenamiento ({yt.mean():.0%} vaso)")
    for hiper in grilla:
        m = sg.construir(fam, **hiper)
        t = time.time()
        m.fit(Xt, yt)
        t_fit = time.time() - t
        t = time.time()
        p = sg.puntaje(m, Xv)
        t_pred = (time.time() - t) / len(yv) * 1e6  # s por millón de píxeles
        auc = me.metricas_umbral_libre(p, yv.astype(bool), np.ones(len(yv), bool))
        fila = dict(familia=fam, hiperparametros=json.dumps(hiper), n_train=len(yt), **auc,
                    t_entrenamiento_s=round(t_fit, 2), t_prediccion_s_por_millon_px=round(t_pred, 2))
        filas.append(fila)
        print(f"  {json.dumps(hiper):60s} AUC-PR {auc['auc_pr']:.4f}  ROC {auc['auc_roc']:.4f}  "
              f"fit {t_fit:6.1f} s  pred {t_pred:6.1f} s/Mpx", flush=True)
        if fam not in mejores or auc["auc_pr"] > mejores[fam]["auc_pr"]:
            mejores[fam] = dict(modelo=m, hiper=hiper, auc_pr=auc["auc_pr"], t_fit=t_fit, n_train=len(yt),
                                n_por_clase=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())))
if not REUSAR:
    pd.DataFrame(filas).to_csv(SALIDA / "grilla_hiperparametros.csv", index=False)
else:
    previo = pd.read_csv(SALIDA / "mejores_modelos.csv").set_index("familia")
    for fam in previo.index:
        modelo, _ = sg.cargar(f"ml_seg_{fam}")
        _, yt, _, _ = muestreo.cargar_muestras(train, "bal", cfg, n_max_por_imagen=sg.N_POR_IMAGEN[fam], semilla=1)
        mejores[fam] = dict(modelo=modelo, hiper=json.loads(previo.loc[fam, "hiperparametros"]),
                            auc_pr=previo.loc[fam, "auc_pr_muestra"], t_fit=previo.loc[fam, "t_entrenamiento_s"],
                            n_train=len(yt), n_por_clase=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())),
                            t_inf=previo.loc[fam, "t_inferencia_s_por_imagen"])

# ---------------------------------------------------------------- 2. mapas de validación
print("\n== Mapas de probabilidad de las imágenes de validación completas" + (" (reutilizados)" if REUSAR else ""))
probs = {f: {} for f in mejores}
t_inf = {f: ([b["t_inf"]] if REUSAR else []) for f, b in mejores.items()}
ref = {}
for i in val:
    if REUSAR:
        ref[i] = pp.cargar_preprocesada(i, cfg)
        for fam in mejores:
            probs[fam][i] = np.load(MAPAS / fam / f"{i}.npy").astype(np.float32)
        continue
    r = pp.cargar_preprocesada(i, cfg)
    ref[i] = r
    stack, _ = features.calcular_stack(r["img"], r["fov"])
    for fam, b in mejores.items():
        prob, t = sg.predecir_desde_stack(b["modelo"], stack, r["fov"])
        probs[fam][i] = prob
        t_inf[fam].append(t)
        (MAPAS / fam).mkdir(parents=True, exist_ok=True)
        np.save(MAPAS / fam / f"{i}.npy", prob.astype(np.float16))
    print(f"  {i}: " + "  ".join(f"{f} {t_inf[f][-1]:.1f} s" for f in mejores), flush=True)

# ---------------------------------------------------------------- 3. umbral, limpieza, métricas, registro
resumen = []
for fam, b in mejores.items():
    P = [probs[fam][i] for i in val]
    G = [ref[i]["gt"] for i in val]
    F = [ref[i]["fov"] for i in val]
    umbral, curva = po.elegir_umbral(P, G, F)
    params, grilla = po.elegir_limpieza(P, G, F, umbral)
    curva.to_csv(SALIDA / f"curva_umbral_{fam}.csv", index=False)
    grilla.to_csv(SALIDA / f"grilla_limpieza_{fam}.csv", index=False)
    por_imagen = []
    for i in val:
        mask = po.postprocesar(probs[fam][i], ref[i]["fov"], **params)
        m = me.metricas_segmentacion(mask, ref[i]["gt"], ref[i]["fov"])
        m.update(me.metricas_umbral_libre(probs[fam][i], ref[i]["gt"], ref[i]["fov"]))
        m.update(descriptores.comparar_estructura(mask, ref[i]["gt"], ref[i]["fov"]))
        por_imagen.append(dict(imagen_id=i, grupo=datos.grupo_de(i), **m))
    t_img = float(np.mean(t_inf[fam]))
    cfg_exp = registro.config(
        tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel", conjunto_evaluado="val",
        clases=["fondo", "vaso"], n_por_clase_train=b["n_por_clase"],
        n_por_clase_val=dict(fondo=int((yv == 0).sum()), vaso=int((yv == 1).sum())),
        features=nombres, n_features=len(nombres), escalado=sg.escalado(fam), seleccion_features="ninguna",
        n_componentes_pca="", modelo=sg.NOMBRES[fam], hiperparametros=b["hiper"],
        tratamiento_desbalance=f"muestreo balanceado 1:1 por imagen ({muestreo.PARAMETROS['n_vaso_por_imagen']} "
                               f"vaso + {muestreo.PARAMETROS['n_vaso_por_imagen']} fondo, mitad del fondo a 1-5 px "
                               "de los vasos); umbral elegido en validación",
        umbral=params["umbral"], postproceso=params,
        tiempo_entrenamiento_s=round(b["t_fit"], 2), tiempo_inferencia_s=round(t_img, 2),
        observaciones=f"Entrenado con la máscara completa de las {len(train)} imágenes de train "
                      f"({sg.N_POR_IMAGEN[fam] or 4000} px por imagen). Hiperparámetros elegidos por AUC-PR "
                      "en la muestra natural de validación; umbral y limpieza por Dice medio en validación. "
                      "Tiempo de inferencia por imagen sin contar el cálculo de features (~13 s).",
    )
    registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
    t = me.resumir(por_imagen)
    tot = t[t.grupo == "todas"].iloc[0]
    resumen.append(dict(familia=fam, modelo=sg.NOMBRES[fam], hiperparametros=json.dumps(b["hiper"]),
                        auc_pr_muestra=b["auc_pr"], umbral=params["umbral"], apertura=params["apertura"],
                        cierre=params["cierre"], min_objeto=params["min_objeto"],
                        dice=tot.dice_media, dice_desvio=tot.dice_desvio, iou=tot.iou_media,
                        sensibilidad=tot.sensibilidad_media, especificidad=tot.especificidad_media,
                        t_entrenamiento_s=b["t_fit"], t_inferencia_s_por_imagen=t_img,
                        experimento_id=cfg_exp["experimento_id"]))
    sg.guardar(b["modelo"], f"ml_seg_{fam}", dict(
        familia=fam, modelo=sg.NOMBRES[fam], hiperparametros=b["hiper"], features=nombres,
        columnas=None, postproceso=params, hash_split=s["hash"], hash_preproceso=pp.hash_config(cfg["parametros"]),
        huella_muestreo=muestreo.huella(cfg["parametros"]), entrenamiento=f"máscara completa, {len(train)} imágenes",
        metricas_val=dict(dice=tot.dice_media, dice_desvio=tot.dice_desvio, sensibilidad=tot.sensibilidad_media,
                          especificidad=tot.especificidad_media), experimento_id=cfg_exp["experimento_id"]))
    print(f"{sg.NOMBRES[fam]:14s} {json.dumps(b['hiper'])}\n"
          f"   umbral {params['umbral']:.3f}  limpieza a{params['apertura']} c{params['cierre']} m{params['min_objeto']}  "
          f"Dice {tot.dice_media:.3f} ± {tot.dice_desvio:.3f}  Se {tot.sensibilidad_media:.3f}  Sp {tot.especificidad_media:.3f}")
pd.DataFrame(resumen).to_csv(SALIDA / "mejores_modelos.csv", index=False)
print(f"\nResumen en {SALIDA / 'mejores_modelos.csv'}")
