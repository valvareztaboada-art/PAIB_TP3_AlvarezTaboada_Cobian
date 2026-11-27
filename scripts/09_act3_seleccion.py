"""Act. 3: selección de features y PCA, con el mejor Random Forest y el mejor k-NN.

Variantes (todas ajustadas sólo con imágenes de train):
    completo     las 41 features
    varianza     sin features casi constantes
    correlacion  sin redundantes (|ρ| > 0,95)
    importancia  10 con mayor importancia por impureza (RF en train)
    permutacion  10 con mayor importancia por permutación, medida en 6 imágenes de
                 train separadas por imagen de las 22 con que se entrena el RF auxiliar
    pca          StandardScaler -> PCA(95 % de la varianza) -> clasificador

Evaluación sobre la muestra natural de validación (tp3.ml.evaluacion). Además guarda las
importancias por impureza (train) y por permutación en validación (sólo para interpretar).

Requiere resultados/act3/mejores_modelos.csv (pixi run act3-modelos).
Uso: pixi run act3-seleccion
"""
import _path  # noqa: F401

import json
import time

import numpy as np
import pandas as pd

from tp3 import preproceso as pp, registro, rutas, splits
from tp3.ml import evaluacion as ev, features, muestreo, seleccion as sel, segmentacion as sg

SALIDA = rutas.RESULTADOS / "act3"
cfg = pp.leer_config()
s = splits.leer_split()
train, val = s["segmentacion"]["train"], s["segmentacion"]["val"]
mejores = pd.read_csv(SALIDA / "mejores_modelos.csv").set_index("familia")
hiper = {f: json.loads(mejores.loc[f, "hiperparametros"]) for f in ("rf", "knn")}

Xv, yv, gv, nombres = muestreo.cargar_muestras(val, "nat", cfg)
nombres = np.array(nombres)
X_rf, y_rf, g_rf, _ = muestreo.cargar_muestras(train, "bal", cfg)

# ---------------------------------------------------------------- selecciones (sólo train)
t = time.time()
rf_full = sg.construir("rf", **hiper["rf"]).fit(X_rf, y_rf)
cols_var = sel.por_varianza(X_rf)
cols_cor, rho = sel.por_correlacion(X_rf)
cols_imp, imp = sel.por_importancia(rf_full, k=10)
sep = train[-6:]
dentro = ~np.isin(g_rf, sep)
rf_aux = sg.construir("rf", **hiper["rf"]).fit(X_rf[dentro], y_rf[dentro])
cols_perm, perm = sel.por_permutacion(rf_aux, X_rf[~dentro], y_rf[~dentro], k=10)
print(f"Selecciones calculadas en {time.time() - t:.0f} s")
selecciones = {
    "completo": np.arange(len(nombres)), "varianza": cols_var, "correlacion": cols_cor,
    "importancia": cols_imp, "permutacion": cols_perm,
}
for k, c in selecciones.items():
    print(f"  {k:12s} {len(c):2d} features" + (f": {', '.join(nombres[c])}" if len(c) <= 12 else ""))

# Importancia por permutación en validación: SÓLO para interpretar qué usa el modelo.
_, perm_val = sel.por_permutacion(rf_full, Xv, yv, k=10)
pd.DataFrame(dict(feature=nombres, familia=[features.familia(n) for n in nombres],
                  importancia_impureza_train=imp, importancia_permutacion_train_separado=perm,
                  importancia_permutacion_val=perm_val)).sort_values(
    "importancia_impureza_train", ascending=False).to_csv(SALIDA / "importancias.csv", index=False)
pd.DataFrame(rho, index=nombres, columns=nombres).round(3).to_csv(SALIDA / "correlacion_spearman.csv")

# ---------------------------------------------------------------- comparación
filas = []
for fam in ("rf", "knn"):
    Xt, yt, _, _ = muestreo.cargar_muestras(train, "bal", cfg, n_max_por_imagen=sg.N_POR_IMAGEN[fam], semilla=1)
    for variante in list(selecciones) + ["pca"]:
        base = sg.construir(fam, **hiper[fam])
        modelo = sel.con_pca(base) if variante == "pca" else sel.con_seleccion(selecciones[variante], base)
        t = time.time()
        modelo.fit(Xt, yt)
        t_fit = time.time() - t
        t = time.time()
        p = sg.puntaje(modelo, Xv)
        t_pred = (time.time() - t) / len(yv) * 1e6
        umbral, por_imagen = ev.evaluar(p, yv, gv)
        r = ev.resumen(por_imagen)
        n_comp = int(modelo.named_steps["pca"].n_components_) if variante == "pca" else ""
        n_feat = len(nombres) if variante == "pca" else len(selecciones[variante])
        cfg_exp = registro.config(
            tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel", conjunto_evaluado=ev.CONJUNTO,
            clases=["fondo", "vaso"], n_por_clase_train=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())),
            features=list(nombres if variante == "pca" else nombres[selecciones[variante]]), n_features=n_feat,
            escalado="StandardScaler" if (fam != "rf" or variante == "pca") else "no (árboles)",
            seleccion_features=variante if variante not in ("completo", "pca") else "ninguna",
            n_componentes_pca=n_comp, modelo=sg.NOMBRES[fam], hiperparametros=hiper[fam],
            tratamiento_desbalance="muestreo balanceado 1:1 por imagen", umbral=umbral,
            tiempo_entrenamiento_s=round(t_fit, 2),
            observaciones=f"Comparación de selección/PCA ({variante}); umbral elegido en la misma muestra de validación.")
        registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
        filas.append(dict(familia=fam, variante=variante, n_features=n_feat, n_componentes_pca=n_comp,
                          umbral=umbral, **r, t_entrenamiento_s=t_fit, t_prediccion_s_por_millon_px=t_pred))
        print(f"{sg.NOMBRES[fam]:14s} {variante:12s} n={n_feat:2d}{f' (PCA {n_comp})' if n_comp else '':10s} "
              f"AUC-PR {r['auc_pr']:.4f}  Dice {r['dice']:.3f}  fit {t_fit:5.1f} s  pred {t_pred:5.1f} s/Mpx", flush=True)
pd.DataFrame(filas).to_csv(SALIDA / "seleccion_features.csv", index=False)
print(f"\n-> {SALIDA / 'seleccion_features.csv'}, importancias.csv, correlacion_spearman.csv")
