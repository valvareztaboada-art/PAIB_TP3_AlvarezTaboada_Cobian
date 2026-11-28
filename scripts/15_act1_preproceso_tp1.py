"""Act. 1 (decisión pendiente): ¿conviene aplicar el preprocesamiento del TP1?

Compara, con los mejores Random Forest y k-NN de la Act. 3 y exactamente los mismos
píxeles de entrenamiento (28 imágenes) y de validación (8), cuatro variantes de la imagen:

    sin preproceso TP1          la imagen base (verde, ×2, normalizada en el FOV)
    corrección de fondo         gaussiano σ = 105 px, por resta (TP1, Retina6)
    CLAHE                       mosaico 112 px, límite 0,01 (TP1)
    corrección de fondo + CLAHE en ese orden (TP1, Retina6)

Para cada variante recalcula los 41 feature maps, entrena y evalúa en la muestra natural
de validación (AUC-PR y Dice). Escribe resultados/act1/preproceso_tp1.csv,
resultados/act1/act1_preproceso_tp1.png y filas en el CSV de experimentos.

Uso: pixi run act1-preproceso-tp1                  (~15 min)
     pixi run act1-preproceso-tp1 --solo-figura    (rehace la figura desde el CSV)
"""
import _path  # noqa: F401

import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from tp3 import preproceso as pp, registro, rutas, splits  # noqa: E402
from tp3.ml import evaluacion as ev, features, muestreo, segmentacion as sg  # noqa: E402

SALIDA = rutas.RESULTADOS / "act1"
cfg = pp.leer_config()
s = splits.leer_split()
train, val = s["segmentacion"]["train"], s["segmentacion"]["val"]
mejores = pd.read_csv(rutas.RESULTADOS / "act3" / "mejores_modelos.csv").set_index("familia")
hiper = {f: json.loads(mejores.loc[f, "hiperparametros"]) for f in ("rf", "knn")}


def figura(tabla):
    """AUC-PR y Dice por variante y modelo -> resultados/act1/act1_preproceso_tp1.png."""
    colores = {"rf": "#1baf7a", "knn": "#2a78d6"}
    etiquetas = ["sin\npreproceso TP1", "corrección\nde fondo", "CLAHE", "fondo\n+ CLAHE"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(wspace=0.3))
    for ax, met, nombre in ((a1, "auc_pr", "AUC-PR"), (a2, "dice", "Dice medio")):
        for k, fam in enumerate(("rf", "knn")):
            d = tabla[tabla.familia == fam].set_index("variante").reindex(pp.VARIANTES_TP1)
            x = np.arange(len(pp.VARIANTES_TP1)) + (k - 0.5) * 0.36
            ax.bar(x, d[met], width=0.34, color=colores[fam], label=sg.NOMBRES[fam])
            for xi, vi in zip(x, d[met]):
                ax.text(xi, vi + 0.002, f"{vi:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(etiquetas)), etiquetas, fontsize=8)
        ax.set_ylim(tabla[met].min() - 0.03, tabla[met].max() + 0.015)
        ax.set_ylabel(f"{nombre} (validación)")
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    a1.set_title("¿Conviene el preprocesamiento del TP1? (mismos píxeles)", loc="left", fontweight="bold")
    a1.legend(frameon=False, fontsize=8)
    fig.savefig(SALIDA / "act1_preproceso_tp1.png", bbox_inches="tight", dpi=150, facecolor="#fcfcfb")


if "--solo-figura" in sys.argv:  # rehacer la figura desde el CSV, sin recalcular
    figura(pd.read_csv(SALIDA / "preproceso_tp1.csv"))
    sys.exit(0)


def muestras_variante(i, variante):
    """Features de la variante en los mismos píxeles que las muestras base de la Act. 3."""
    if not muestreo.muestra_vigente(i, cfg):
        muestreo.guardar_muestra(i, cfg)
    with np.load(muestreo.ruta_muestra(i, cfg)) as z:
        base = {k: z[k] for k in ("X_bal", "y_bal", "idx_bal", "X_nat", "y_nat", "idx_nat")}
    if variante == pp.VARIANTES_TP1[0]:
        return i, base
    r = pp.cargar_preprocesada(i, cfg)
    img = pp.aplicar_tp1(r["img"], r["fov"], variante)
    plano = features.calcular_stack(img, r["fov"])[0].reshape(-1, 41)
    return i, dict(base, X_bal=plano[base["idx_bal"]], X_nat=plano[base["idx_nat"]])


def juntar(datos, ids, tipo, n_por_imagen=None):
    Xs, ys, gs = [], [], []
    for k, i in enumerate(ids):
        X, y = datos[i][f"X_{tipo}"], datos[i][f"y_{tipo}"]
        if n_por_imagen:
            # Misma submuestra en todas las variantes: semilla fija por imagen.
            sel = muestreo._estratificado(y, n_por_imagen, np.random.default_rng(1000 + k))
            X, y = X[sel], y[sel]
        Xs.append(X), ys.append(y), gs.append(np.full(len(y), i))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


filas = []
t0 = time.time()
for variante in pp.VARIANTES_TP1:
    datos = dict(Parallel(n_jobs=4)(delayed(muestras_variante)(i, variante) for i in train + val))
    Xv, yv, gv = juntar(datos, val, "nat")
    for fam in ("rf", "knn"):
        Xt, yt, _ = juntar(datos, train, "bal", sg.N_POR_IMAGEN[fam])
        modelo = sg.construir(fam, **hiper[fam]).fit(Xt, yt)
        umbral, por_imagen = ev.evaluar(sg.puntaje(modelo, Xv), yv, gv)
        r = ev.resumen(por_imagen)
        preproceso = dict(cfg["parametros"], tp1=variante,
                          **({} if variante == pp.VARIANTES_TP1[0] else pp.PARAMETROS_TP1))
        cfg_exp = registro.config(
            tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel", conjunto_evaluado=ev.CONJUNTO,
            clases=["fondo", "vaso"], n_por_clase_train=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())),
            preproceso=preproceso, features=features.nombres_features(), n_features=41,
            escalado=sg.escalado(fam), seleccion_features="ninguna", modelo=sg.NOMBRES[fam],
            hiperparametros=hiper[fam], umbral=umbral, tratamiento_desbalance="muestreo balanceado 1:1",
            observaciones=f"Act. 1: comparación del preprocesamiento del TP1 ({variante}); mismos píxeles en "
                          "todas las variantes.")
        registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
        filas.append(dict(variante=variante, familia=fam, modelo=sg.NOMBRES[fam], umbral=umbral, **r))
        print(f"{variante:30s} {sg.NOMBRES[fam]:14s} AUC-PR {r['auc_pr']:.4f}  Dice {r['dice']:.3f} ± "
              f"{r['dice_desvio']:.3f}  Se {r['sensibilidad']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
tabla = pd.DataFrame(filas)
tabla.to_csv(SALIDA / "preproceso_tp1.csv", index=False)
figura(tabla)
print(f"\n-> {SALIDA / 'preproceso_tp1.csv'}, act1_preproceso_tp1.png")
