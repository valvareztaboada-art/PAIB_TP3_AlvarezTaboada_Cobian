"""Act. 3 (cuánta anotación) y Act. 2 (experimento de data leakage), con el mejor Random Forest.

Curva de anotación: entrenar con n píxeles anotados por imagen (mitad vaso, mitad
fondo, de la muestra balanceada) en
    - las 28 imágenes de entrenamiento, y
    - sólo 3 imágenes (subconjunto "3" del split, una por grupo; comparable a trazos),
con 3 semillas por punto. Evaluación en la muestra natural de validación.

Leakage: el mismo modelo y las mismas features, dos formas de separar:
    por imagen  entrena con los píxeles de las 28 imágenes de train y evalúa con los
                de las 8 de validación (retinas nunca vistas)
    mezclado    junta los píxeles de las 36 imágenes y los separa al azar 80/20
Ambos se evalúan sobre píxeles de la muestra balanceada (prior 50 %, umbral 0,5).

Requiere resultados/act3/mejores_modelos.csv.
Uso: pixi run act3-anotacion   (~10 min)
"""
import _path  # noqa: F401

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tp3 import metricas as me, preproceso as pp, registro, rutas, splits
from tp3.ml import evaluacion as ev, muestreo, segmentacion as sg

SALIDA = rutas.RESULTADOS / "act3"
cfg = pp.leer_config()
s = splits.leer_split()
train, val = s["segmentacion"]["train"], s["segmentacion"]["val"]
tres = s["eficiencia_datos"]["3"]
hiper = json.loads(pd.read_csv(SALIDA / "mejores_modelos.csv").set_index("familia").loc["rf", "hiperparametros"])
Xv, yv, gv, nombres = muestreo.cargar_muestras(val, "nat", cfg)

# ---------------------------------------------------------------- curva de anotación
PX_POR_IMAGEN = (20, 50, 100, 250, 1000, 4000)
filas = []
for escenario, ids in (("28 imágenes", train), ("3 imágenes", tres)):
    for n in PX_POR_IMAGEN:
        for semilla in (0, 1, 2):
            Xt, yt, _, _ = muestreo.cargar_muestras(ids, "bal", cfg, n_max_por_imagen=n, semilla=semilla)
            # La semilla cambia qué píxeles se toman como anotados; el RF usa siempre la misma.
            modelo = sg.construir("rf", **hiper).fit(Xt, yt)
            umbral, por_imagen = ev.evaluar(sg.puntaje(modelo, Xv), yv, gv)
            r = ev.resumen(por_imagen)
            if semilla == 0:
                cfg_exp = registro.config(
                    tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel", conjunto_evaluado=ev.CONJUNTO,
                    clases=["fondo", "vaso"], n_por_clase_train=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())),
                    features=nombres, n_features=len(nombres), escalado="no (árboles)", seleccion_features="ninguna",
                    modelo=sg.NOMBRES["rf"], hiperparametros=hiper, umbral=umbral,
                    tratamiento_desbalance="muestreo balanceado 1:1",
                    observaciones=f"Curva de anotación: {escenario} × {n} píxeles anotados por imagen "
                                  f"({len(yt)} en total, semilla 0 de 3).")
                registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
            filas.append(dict(escenario=escenario, n_imagenes=len(ids), px_por_imagen=n, px_total=len(yt),
                              semilla=semilla, umbral=umbral, **r))
        d = pd.DataFrame(filas)
        d = d[(d.escenario == escenario) & (d.px_por_imagen == n)]
        print(f"{escenario:12s} {n:5d} px/img ({d.px_total.iloc[0]:6d} total)  "
              f"Dice {d.dice.mean():.3f} ± {d.dice.std():.3f}  AUC-PR {d.auc_pr.mean():.3f}", flush=True)
pd.DataFrame(filas).to_csv(SALIDA / "curva_anotacion.csv", index=False)

# ---------------------------------------------------------------- leakage
print("\n== Experimento de leakage")
Xt, yt, gt_, _ = muestreo.cargar_muestras(train, "bal", cfg)
Xb, yb, gb, _ = muestreo.cargar_muestras(val, "bal", cfg)
X_all, y_all, g_all = np.concatenate([Xt, Xb]), np.concatenate([yt, yb]), np.concatenate([gt_, gb])
idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=s["semilla"])
casos = {
    "por imagen": (Xt, yt, Xb, yb, gb),
    "mezclado": (X_all[idx_tr], y_all[idx_tr], X_all[idx_te], y_all[idx_te], g_all[idx_te]),
}
fl = []
for nombre, (Xa, ya, Xe, ye, ge) in casos.items():
    modelo = sg.construir("rf", **hiper).fit(Xa, ya)
    p = sg.puntaje(modelo, Xe)
    _, por_imagen = ev.evaluar(p, ye, ge, umbral=0.5)
    m = me.metricas_segmentacion(p >= 0.5, ye.astype(bool), np.ones(len(ye), bool))
    m.update(me.metricas_umbral_libre(p, ye.astype(bool), np.ones(len(ye), bool)))
    n_img_test = len(set(ge))
    comparten = len(set(ge) & set(gt_ if nombre == "por imagen" else g_all[idx_tr]))
    cfg_exp = registro.config(
        tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel",
        conjunto_evaluado=f"leakage: {nombre}", clases=["fondo", "vaso"],
        n_por_clase_train=dict(fondo=int((ya == 0).sum()), vaso=int((ya == 1).sum())),
        n_por_clase_test=dict(fondo=int((ye == 0).sum()), vaso=int((ye == 1).sum())),
        features=nombres, n_features=len(nombres), escalado="no (árboles)", modelo=sg.NOMBRES["rf"],
        hiperparametros=hiper, umbral=0.5, tratamiento_desbalance="muestreo balanceado 1:1 (train y test)",
        observaciones=("Split por imagen: test = píxeles de las 8 imágenes de validación." if nombre == "por imagen"
                       else "Píxeles de las 36 imágenes mezclados al azar 80/20: train y test comparten retinas."))
    registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
    fl.append(dict(separacion=nombre, n_train=len(ya), n_test=len(ye), imagenes_test=n_img_test,
                   imagenes_test_vistas_en_train=comparten, **{k: m[k] for k in
                   ("dice", "sensibilidad", "especificidad", "accuracy", "auc_roc", "auc_pr")}))
    print(f"{nombre:11s} Dice {m['dice']:.4f}  AUC-ROC {m['auc_roc']:.4f}  AUC-PR {m['auc_pr']:.4f}  "
          f"accuracy {m['accuracy']:.4f}  (imágenes de test vistas en train: {comparten}/{n_img_test})")
pd.DataFrame(fl).to_csv(SALIDA / "leakage.csv", index=False)
