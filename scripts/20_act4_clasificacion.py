"""Act. 4, paso 3: clasificación sano / glaucoma / RD con k-NN, SVM y Random Forest (CV anidada).

Sobre las 36 imágenes de desarrollo (el test no se toca: Act. 7):
  1. Para cada conjunto de features y modelo, CV externa = los 5 folds estratificados del split,
     con búsqueda de hiperparámetros (y de k de SelectKBest) por CV interna de 3 folds.
  2. La misma CV repetida con 10 particiones al azar (semillas 1-10): variabilidad entre folds y
     entre particiones.
  3. Matriz de confusión y métricas por clase con las predicciones fuera de fold; train vs
     validación por fold (¿memoriza?).
  4. Importancia por permutación conjunta (familia · ROI) en validación para el mejor modelo y
     para el Random Forest con vasculares del gold standard y predichos.
  5. Modelo final de cada familia, entrenado con las 36, en modelos/ml_clf_* (para el widget y la Act. 7).

Salidas en resultados/act4/: cv_por_fold.csv, cv_resumen.csv, predicciones_oof.csv,
importancia_*.csv, seleccion_frecuencia.csv, act4_cv.png, act4_confusion.png, act4_importancia.png,
y filas en el CSV de experimentos.
Uso: pixi run act4-clasificacion                   (~35 min)
     pixi run act4-clasificacion --solo-registro   (resumen y CSV de experimentos desde los CSV de la CV)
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
from scipy import stats  # noqa: E402

from tp3 import datos, metricas as me, preproceso as pp, registro, rutas, splits  # noqa: E402
from tp3.ml import clasificacion as cl  # noqa: E402

SALIDA = cl.CARPETA
SEMILLAS = list(range(1, 11))
COLORES = {"dummy": "#999999", "knn": "#2a78d6", "svm": "#8a4fd3", "rf": "#1baf7a"}
ETIQ_CONJ = {"textura": "textura", "vascular_gt": "vascular\n(GT)", "vascular_pred": "vascular\n(predicha)",
             "completo_gt": "textura +\nvascular (GT)", "completo_pred": "textura +\nvascular (pred.)"}
t0 = time.time()
s = splits.leer_split()
ids = list(s["clasificacion"]["desarrollo"])
tex, vasc = cl.leer_descriptores()
matrices = {c: cl.matriz(c, tex, vasc) for c in cl.CONJUNTOS}
y = matrices["textura"][1].loc[ids]


def trabajo(conjunto, familia, semilla):
    X = matrices[conjunto][0].loc[ids]
    folds = cl.folds_split(ids, s) if semilla == 0 else cl.folds_semilla(y.values, semilla)
    por_fold, preds = cl.cv_externa(familia, X, y, folds, semilla)
    for f in por_fold:
        f.update(conjunto=conjunto, familia=familia, semilla=semilla)
    preds = preds.assign(conjunto=conjunto, familia=familia, semilla=semilla)
    return por_fold, preds


# ---------------------------------------------------------------- 1-2. CV anidada (+ repeticiones)
SOLO_REGISTRO = "--solo-registro" in sys.argv  # rehace resumen y registro desde los CSV, sin recalcular
if SOLO_REGISTRO:
    por_fold = pd.read_csv(SALIDA / "cv_por_fold.csv")
    preds = pd.read_csv(SALIDA / "predicciones_oof.csv")
else:
    trabajos = [(c, f, sem) for c in cl.CONJUNTOS for f in cl.MODELOS for sem in [0] + SEMILLAS]
    print(f"{len(trabajos)} validaciones cruzadas anidadas (5 conjuntos × 4 modelos × 11 particiones)...", flush=True)
    res = Parallel(n_jobs=-1, verbose=5)(delayed(trabajo)(*t) for t in trabajos)
    por_fold = pd.DataFrame([f for r in res for f in r[0]])
    preds = pd.concat([r[1] for r in res], ignore_index=True)
    por_fold.to_csv(SALIDA / "cv_por_fold.csv", index=False)
    preds[preds.semilla == 0].to_csv(SALIDA / "predicciones_oof.csv", index=False)
    print(f"CV terminada ({time.time() - t0:.0f} s)", flush=True)

# ---------------------------------------------------------------- 3. resumen y registro
resumen = []
cfg_pre = pp.leer_config()["parametros"]
ORIGEN_MASCARA = {"textura": "ninguna", "vascular_gt": "gold standard", "completo_gt": "gold standard",
                  "vascular_pred": "RF de la Act. 3 fuera de fold", "completo_pred": "RF de la Act. 3 fuera de fold"}
# Filas de corridas anteriores de este script (por si cambió la identidad de los experimentos).
registro.quitar(lambda f: f.get("observaciones", "").startswith("Act. 4: conjunto de features"))
for (conj, fam), d in por_fold.groupby(["conjunto", "familia"], sort=False):
    d0 = d[d.semilla == 0]
    p0 = preds[(preds.conjunto == conj) & (preds.familia == fam) & (preds.semilla == 0)]
    m = me.metricas_clasificacion(p0.grupo, p0.prediccion)
    por_particion = d.groupby("semilla").accuracy_balanceada.mean()
    fila = dict(conjunto=conj, familia=fam, modelo=cl.NOMBRES[fam], n_features=matrices[conj][0].shape[1],
                acc_bal_media=d0.accuracy_balanceada.mean(), acc_bal_desvio=d0.accuracy_balanceada.std(),
                acc_media=d0.accuracy.mean(), f1_macro_media=d0.f1_macro.mean(), f1_macro_desvio=d0.f1_macro.std(),
                acc_train_media=d0.accuracy_train.mean(), acc_bal_oof=m["accuracy_balanceada"],
                acc_bal_particiones_media=por_particion.mean(), acc_bal_particiones_desvio=por_particion.std(),
                acc_bal_particiones_min=por_particion.min(), acc_bal_particiones_max=por_particion.max(),
                acc_bal_folds_min=d.accuracy_balanceada.min(), acc_bal_folds_max=d.accuracy_balanceada.max(),
                **{f"f1_{c}": m["por_clase"][c]["f1"] for c in datos.CLASES},
                **{f"sens_{c}": m["por_clase"][c]["sensibilidad"] for c in datos.CLASES},
                matriz=json.dumps(m["matriz"]))
    resumen.append(fila)
    cfg_exp = registro.config(
        tarea="clasificacion", enfoque="ML clasico", unidad_muestra="imagen",
        conjunto_evaluado="desarrollo, CV externa 5 folds del split (anidada)", clases=datos.CLASES,
        n_por_clase_train={c: int((y == c).sum() * 4 / 5) for c in datos.CLASES},
        n_por_clase_val={c: int((y == c).sum()) for c in datos.CLASES},
        preproceso=cfg_pre,
        features=dict(conjunto=conj, mascara_vascular=ORIGEN_MASCARA[conj], columnas=list(matrices[conj][0].columns)),
        n_features=matrices[conj][0].shape[1],
        escalado="StandardScaler (en cada fold)",
        seleccion_features="SelectKBest ANOVA F, k elegido por CV interna" if fam != "dummy" else "ninguna",
        modelo=cl.NOMBRES[fam], hiperparametros=dict(grilla=str(cl.grilla(fam, matrices[conj][0].shape[1])),
                                                    por_fold=list(d0.hiperparametros)),
        tratamiento_desbalance="clases balanceadas (12/12/12); folds estratificados",
        tiempo_entrenamiento_s=round(float(d0.segundos.mean()), 2),  # por fold, con la búsqueda interna
        observaciones=f"Act. 4: conjunto de features '{conj}'. CV anidada (interna 3 folds, scoring accuracy "
                      "balanceada). Vasculares 'pred' desde máscaras fuera de fold.")
    metr = dict(m, acc_bal_por_fold=list(d0.accuracy_balanceada), acc_train_por_fold=list(d0.accuracy_train),
                acc_bal_media_folds=fila["acc_bal_media"], acc_bal_desvio_folds=fila["acc_bal_desvio"],
                acc_bal_10_particiones=dict(media=fila["acc_bal_particiones_media"],
                                            desvio=fila["acc_bal_particiones_desvio"],
                                            min=fila["acc_bal_particiones_min"], max=fila["acc_bal_particiones_max"]))
    imagenes = [dict(imagen_id=r["imagen_id"], grupo=r["grupo"], prediccion=r["prediccion"], fold=int(r["fold"]),
                     probabilidades={c: float(r[f"prob_{c}"]) for c in datos.CLASES})
                for r in p0.to_dict("records")]
    registro.registrar(registro.filas_clasificacion(cfg_exp, metr, imagenes))
resumen = pd.DataFrame(resumen)
resumen.to_csv(SALIDA / "cv_resumen.csv", index=False)
if SOLO_REGISTRO:
    print(f"Resumen y registro rehechos: {len(resumen)} experimentos.")
    sys.exit(0)
pd.set_option("display.width", 220)
print(resumen[["conjunto", "modelo", "acc_bal_media", "acc_bal_desvio", "acc_train_media",
               "acc_bal_particiones_media", "acc_bal_particiones_desvio", "f1_sano", "f1_glaucoma", "f1_rd"]]
      .round(3).to_string(index=False))

# Mejor modelo aplicable a una imagen nueva (sin gold standard): por la media de las 11 particiones.
aplicables = resumen[~resumen.conjunto.str.endswith("_gt") & (resumen.familia != "dummy")]
mejor = aplicables.sort_values("acc_bal_particiones_media", ascending=False).iloc[0]
print(f"\nMejor modelo aplicable: {mejor.modelo} con '{mejor.conjunto}' "
      f"(acc. balanceada {mejor.acc_bal_particiones_media:.3f} ± {mejor.acc_bal_particiones_desvio:.3f})")

# ---------------------------------------------------------------- 4. importancia
folds0 = cl.folds_split(ids, s)
casos = {("mejor", mejor.conjunto, mejor.familia)}
casos |= {("rf", "completo_gt", "rf"), ("rf", "completo_pred", "rf")}
importancias = []
for _, conj, fam in sorted(casos):
    X = matrices[conj][0].loc[ids]
    for por in ("familia_roi", "columna"):
        imp = cl.importancia_permutacion(fam, X, y, folds0, cl.grupos_de_columnas(X.columns, por),
                                         n_repeticiones=30 if por == "familia_roi" else 10)
        importancias.append(imp.assign(conjunto=conj, familia=fam, agrupacion=por))
    print(f"  importancia {fam} / {conj} ({time.time() - t0:.0f} s)", flush=True)
importancias = pd.concat(importancias, ignore_index=True)
importancias.to_csv(SALIDA / "importancia_permutacion.csv", index=False)

# Frecuencia con que SelectKBest elige cada feature (mejor modelo, 55 folds) y test univariado.
sel = por_fold[(por_fold.conjunto == mejor.conjunto) & (por_fold.familia == mejor.familia)]
conteo = pd.Series([c for lista in sel.features_elegidas for c in lista]).value_counts() / len(sel)
Xb = matrices[mejor.conjunto][0].loc[ids]
univ = pd.DataFrame([dict(feature=c, frecuencia_seleccion=conteo.get(c, 0.0),
                          kruskal_p=stats.kruskal(*[Xb.loc[y == g, c].dropna() for g in datos.CLASES]).pvalue,
                          **{f"mediana_{g}": Xb.loc[y == g, c].median() for g in datos.CLASES})
                     for c in Xb.columns]).sort_values(["frecuencia_seleccion", "kruskal_p"], ascending=[False, True])
univ.to_csv(SALIDA / "seleccion_frecuencia.csv", index=False)
print(univ.head(15).round(4).to_string(index=False))

# ---------------------------------------------------------------- 5. modelos finales (las 36 imágenes)
for fam in ("knn", "svm", "rf"):
    X = matrices[mejor.conjunto][0].loc[ids].astype(float)
    modelo, gs = cl.buscar(fam, X.values, y.values, semilla=0)
    r = resumen[(resumen.conjunto == mejor.conjunto) & (resumen.familia == fam)].iloc[0]
    cl.guardar_final(modelo, f"ml_clf_{fam}", dict(
        familia=fam, modelo=cl.NOMBRES[fam], conjunto_features=mejor.conjunto, features=list(X.columns),
        clases=list(modelo.classes_), hiperparametros=gs.best_params_, entrenado_con=ids,
        es_el_mejor=bool(fam == mejor.familia),
        cv=dict(acc_bal_media=r.acc_bal_media, acc_bal_desvio=r.acc_bal_desvio,
                acc_bal_particiones_media=r.acc_bal_particiones_media,
                acc_bal_particiones_desvio=r.acc_bal_particiones_desvio, acc_train_media=r.acc_train_media),
        features_elegidas=cl.columnas_elegidas(modelo, X.columns)))
print("Modelos finales en modelos/ml_clf_{knn,svm,rf}")

# ---------------------------------------------------------------- figuras
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw=dict(width_ratios=[3, 1.3], wspace=0.25))
rng = np.random.default_rng(0)
ancho = 0.2
for j, fam in enumerate(cl.MODELOS):
    for k, conj in enumerate(cl.CONJUNTOS):
        x = k + (j - 1.5) * ancho
        d = por_fold[(por_fold.conjunto == conj) & (por_fold.familia == fam)]
        part = d.groupby("semilla").accuracy_balanceada.mean()
        a1.scatter(x + rng.uniform(-0.05, 0.05, len(part)), part, s=8, color=COLORES[fam], alpha=0.5, linewidths=0)
        d0 = d[d.semilla == 0].accuracy_balanceada
        a1.errorbar(x, d0.mean(), yerr=d0.std(), fmt="o", color=COLORES[fam], ms=5, capsize=2,
                    label=cl.NOMBRES[fam] if k == 0 else None)
a1.axhline(1 / 3, color="#999", ls=":", lw=1)
a1.set_xticks(range(len(cl.CONJUNTOS)), [ETIQ_CONJ[c] for c in cl.CONJUNTOS], fontsize=8)
a1.set_ylabel("accuracy balanceada (validación)")
a1.set_ylim(0, 1.02)
a1.set_title("CV anidada: media ± desvío entre los 5 folds del split; puntos = media de cada una de las 10 "
             "particiones al azar", fontsize=9, loc="left")
a1.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
d = por_fold[(por_fold.semilla == 0) & (por_fold.conjunto == mejor.conjunto)]
for j, fam in enumerate(cl.MODELOS[1:]):
    dd = d[d.familia == fam]
    a2.plot([j - 0.15, j + 0.15], [dd.accuracy_train.mean(), dd.accuracy.mean()], color=COLORES[fam], lw=1)
    a2.scatter([j - 0.15] * len(dd), dd.accuracy_train, color=COLORES[fam], marker="s", s=14, alpha=0.6)
    a2.scatter([j + 0.15] * len(dd), dd.accuracy, color=COLORES[fam], s=14, alpha=0.6)
a2.set_xticks(range(3), [f"{cl.NOMBRES[f]}\ntrain ■  val ●" for f in cl.MODELOS[1:]], fontsize=8)
a2.set_ylim(0, 1.05)
a2.set_ylabel("accuracy por fold")
a2.set_title(f"¿Memoriza? ({ETIQ_CONJ[mejor.conjunto].replace(chr(10), ' ')})", fontsize=9, loc="left")
for ax in (a1, a2):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
fig.savefig(SALIDA / "act4_cv.png", bbox_inches="tight", dpi=140, facecolor="#fcfcfb")

fig, ejes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.45))
etiq = ["sano", "glaucoma", "RD"]
for ax, (conj, fam) in zip(ejes, [(mejor.conjunto, mejor.familia), ("completo_gt", mejor.familia),
                                  ("textura", mejor.familia)]):
    r = resumen[(resumen.conjunto == conj) & (resumen.familia == fam)].iloc[0]
    M = np.array(json.loads(r.matriz))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=12)
    for a in range(3):
        for b in range(3):
            ax.text(b, a, M[a, b], ha="center", va="center", color="white" if M[a, b] > 6 else "#1d1d1b")
    ax.set_xticks(range(3), etiq, fontsize=8)
    ax.set_yticks(range(3), etiq, fontsize=8)
    ax.set_xlabel("predicho", fontsize=8)
    ax.set_ylabel("real", fontsize=8)
    ax.set_title(f"{cl.NOMBRES[fam]} · {ETIQ_CONJ[conj].replace(chr(10), ' ')}\nacc. bal. fuera de fold "
                 f"{r.acc_bal_oof:.2f}", fontsize=8, loc="left")
fig.suptitle("Matrices de confusión fuera de fold (36 imágenes de desarrollo, folds del split)", x=0.125, ha="left",
             fontweight="bold", fontsize=10, y=1.05)
fig.savefig(SALIDA / "act4_confusion.png", bbox_inches="tight", dpi=140, facecolor="#fcfcfb")

casos_fig = [(mejor.conjunto, mejor.familia), ("completo_gt", "rf"), ("completo_pred", "rf")]
casos_fig = list(dict.fromkeys(casos_fig))
fig, ejes = plt.subplots(1, len(casos_fig), figsize=(5 * len(casos_fig), 5), gridspec_kw=dict(wspace=0.9))
for ax, (conj, fam) in zip(np.atleast_1d(ejes), casos_fig):
    d = importancias[(importancias.conjunto == conj) & (importancias.familia == fam)
                     & (importancias.agrupacion == "familia_roi")].head(12)[::-1]
    color = ["#eb6834" if g.startswith("vascular") else "#2a78d6" for g in d.grupo]
    ax.barh(d.grupo, d.caida_media, xerr=d.caida_desvio / np.sqrt(30 * 5), color=color)
    ax.axvline(0, color="#999", lw=1)
    ax.set_title(f"{cl.NOMBRES[fam]} · {ETIQ_CONJ[conj].replace(chr(10), ' ')}", fontsize=9, loc="left")
    ax.set_xlabel("caída de accuracy balanceada al permutar", fontsize=8)
    ax.tick_params(labelsize=8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
fig.suptitle("Importancia por permutación conjunta (familia · ROI), en validación; naranja = vascular, "
             "azul = textura", x=0.08, ha="left", fontweight="bold", fontsize=10, y=1.0)
fig.savefig(SALIDA / "act4_importancia.png", bbox_inches="tight", dpi=140, facecolor="#fcfcfb")
print(f"\n-> {SALIDA}  ({time.time() - t0:.0f} s)")
