"""Act. 2: experimento de leakage con píxeles VECINOS (complementa scripts/11).

En scripts/11 los píxeles muestreados están dispersos (~4000 de 1,7 M por imagen):
casi nunca hay un vecino de un píxel de test en train, y la diferencia entre
mezclar y separar por imagen es nula. El leakage aparece cuando se mezclan píxeles
contiguos, cuyas features son casi idénticas (los filtros miran ventanas de varios
px), y el modelo puede memorizar. Acá se toman bloques densos de 48×48 px y se
comparan, con los mismos píxeles:

    por imagen  train = bloques de imágenes de train; test = bloques de las de validación
    mezclado    todos los píxeles de todos los bloques, separados al azar 80/20
                (cada píxel de test tiene a sus vecinos en train)

con tres modelos: el Random Forest elegido (hojas >= 5), un Random Forest que
memoriza (sin límite de profundidad, hojas de 1) y k-NN con k = 1.

Uso: pixi run act2-leakage-vecinos   (~6 min)
"""
import _path  # noqa: F401

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from tp3 import metricas as me, postproceso as po, preproceso as pp, registro, rutas, splits
from tp3.ml import features, segmentacion as sg

SALIDA = rutas.RESULTADOS / "act3"
LADO, BLOQUES = 48, 6
s = splits.leer_split()
train_ids = s["eficiencia_datos"]["10"]       # 10 imágenes de train (estratificadas)
val_ids = s["segmentacion"]["val"]
cfg = pp.leer_config()


def bloques(i):
    """BLOQUES bloques densos de LADO×LADO px con algo de vaso, dentro del FOV."""
    r = pp.cargar_preprocesada(i, cfg)
    stack, _ = features.calcular_stack(r["img"], r["fov"])
    rng = np.random.default_rng(int(i[:2]) * 7 + len(i))
    fov_m = pp.erosionar_fov(r["fov"], LADO)
    filas, cols = np.nonzero(fov_m & r["gt"])
    X, y, b = [], [], []
    for k in range(BLOQUES):
        j = rng.integers(len(filas))
        f0, c0 = filas[j] - LADO // 2, cols[j] - LADO // 2
        X.append(stack[f0:f0 + LADO, c0:c0 + LADO].reshape(-1, stack.shape[-1]))
        y.append(r["gt"][f0:f0 + LADO, c0:c0 + LADO].ravel())
        b.append(np.full(LADO * LADO, f"{i}#{k}"))
    return i, np.concatenate(X), np.concatenate(y).astype(np.uint8), np.concatenate(b)


datos_bloques = {i: (X, y, b) for i, X, y, b in
                 Parallel(n_jobs=4)(delayed(bloques)(i) for i in train_ids + val_ids)}
juntar = lambda ids: tuple(np.concatenate([datos_bloques[i][k] for i in ids]) for k in range(3))  # noqa: E731
Xtr, ytr, btr = juntar(train_ids)
Xva, yva, bva = juntar(val_ids)
Xall, yall, ball = juntar(train_ids + val_ids)
idx_a, idx_b = train_test_split(np.arange(len(yall)), test_size=0.2, stratify=yall, random_state=s["semilla"])
print(f"{len(train_ids)} + {len(val_ids)} imágenes × {BLOQUES} bloques de {LADO}×{LADO}: {len(yall)} píxeles, "
      f"{yall.mean():.1%} vaso")

hiper_rf = dict(n_estimators=300, max_depth=None, min_samples_leaf=5)
modelos = {
    "Random Forest (hojas >= 5, el elegido)": ("rf", hiper_rf),
    "Random Forest que memoriza (hojas de 1)": ("rf", dict(n_estimators=300, max_depth=None, min_samples_leaf=1)),
    "k-NN, k = 1": ("knn", dict(n_neighbors=1)),
}
filas = []
for nombre, (fam, hiper) in modelos.items():
    for sep, (Xa, ya, Xe, ye) in {"por imagen": (Xtr, ytr, Xva, yva),
                                  "mezclado (vecinos)": (Xall[idx_a], yall[idx_a], Xall[idx_b], yall[idx_b])}.items():
        m = sg.construir(fam, **hiper).fit(Xa, ya)
        p = sg.puntaje(m, Xe)
        f1 = np.ones(len(ye), bool)
        auc = me.metricas_umbral_libre(p, ye.astype(bool), f1)
        u, _ = po.elegir_umbral([p], [ye.astype(bool)], [f1])
        met = me.metricas_segmentacion(p >= u, ye.astype(bool), f1)
        filas.append(dict(modelo=nombre, separacion=sep, n_train=len(ya), n_test=len(ye),
                          dice=met["dice"], auc_pr=auc["auc_pr"], auc_roc=auc["auc_roc"], umbral=u))
        cfg_exp = registro.config(
            tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel",
            conjunto_evaluado=f"leakage con vecinos: {sep}", clases=["fondo", "vaso"],
            n_por_clase_train=dict(fondo=int((ya == 0).sum()), vaso=int((ya == 1).sum())),
            n_por_clase_test=dict(fondo=int((ye == 0).sum()), vaso=int((ye == 1).sum())),
            features=features.nombres_features(), n_features=41, modelo=nombre, hiperparametros=hiper,
            umbral=u, tratamiento_desbalance="ninguno (bloques densos, proporción natural)",
            observaciones=f"Bloques densos de {LADO}x{LADO} px ({BLOQUES} por imagen) de {len(train_ids)} imágenes de "
                          f"train y {len(val_ids)} de validación. Umbral = máximo Dice en el mismo test (comparativo).")
        fila = dict(cfg_exp, imagen_id="AGREGADO", grupo="todos", dice=met["dice"], auc_pr=auc["auc_pr"],
                    auc_roc=auc["auc_roc"], sensibilidad=met["sensibilidad"], especificidad=met["especificidad"])
        registro.registrar([fila])
        print(f"{nombre:42s} {sep:20s} Dice {met['dice']:.3f}  AUC-PR {auc['auc_pr']:.3f}  AUC-ROC {auc['auc_roc']:.3f}",
              flush=True)
pd.DataFrame(filas).to_csv(SALIDA / "leakage_vecinos.csv", index=False)
