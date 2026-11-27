"""Act. 3: referencia no supervisada (k-means y GMM con 2 grupos) en validación.

Se ajustan en cada imagen de validación por separado, sin etiquetas, sobre 50 000
píxeles del FOV, y se aplican a todo el FOV. El grupo "vaso" es el de menor
intensidad media (los vasos son oscuros en el verde). Dos espacios:

    intensidad        sólo el verde preprocesado
    multicaracteristica  las 41 features estandarizadas en la imagen

Evaluación sobre las imágenes completas de validación, como los modelos supervisados.
Uso: pixi run act3-no-supervisado   (~3 min)
"""
import _path  # noqa: F401

import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from tp3 import datos, metricas as me, preproceso as pp, registro, rutas, splits
from tp3.ml import features

SALIDA = rutas.RESULTADOS / "act3"
cfg = pp.leer_config()
val = splits.leer_split()["segmentacion"]["val"]
N_AJUSTE = 50_000

resultados = {}
t0 = time.time()
for i in val:
    r = pp.cargar_preprocesada(i, cfg)
    stack, nombres = features.calcular_stack(r["img"], r["fov"])
    X_all = stack[r["fov"]]
    inten = X_all[:, :1]
    rng = np.random.default_rng(0)
    sub = rng.choice(len(X_all), N_AJUSTE, replace=False)
    Xs = StandardScaler().fit(X_all[sub])
    espacios = {"intensidad": inten, "multicaracteristica": Xs.transform(X_all)}
    for esp, X in espacios.items():
        for metodo in ("k-means", "GMM"):
            m = (KMeans(2, n_init=5, random_state=0) if metodo == "k-means"
                 else GaussianMixture(2, covariance_type="diag" if esp != "intensidad" else "full", random_state=0))
            m.fit(X[sub])
            etiqueta = m.predict(X)
            # grupo vaso = el más oscuro (menor intensidad media en el verde)
            vaso = int(np.argmin([inten[etiqueta == k, 0].mean() for k in (0, 1)]))
            pred = np.zeros_like(r["gt"])
            pred[r["fov"]] = etiqueta == vaso
            met = me.metricas_segmentacion(pred, r["gt"], r["fov"])
            if metodo == "GMM":
                prob = np.zeros(r["gt"].shape, np.float32)
                prob[r["fov"]] = m.predict_proba(X)[:, vaso]
                met.update(me.metricas_umbral_libre(prob, r["gt"], r["fov"], max_pixeles=300_000))
            met["fraccion_predicha_vaso"] = float(pred[r["fov"]].mean())
            resultados.setdefault((metodo, esp), []).append(dict(imagen_id=i, grupo=datos.grupo_de(i), **met))
    print(f"{i} listo ({time.time() - t0:.0f} s)", flush=True)

filas = []
for (metodo, esp), por_imagen in resultados.items():
    cfg_exp = registro.config(
        tarea="segmentacion", enfoque="no supervisado", unidad_muestra="pixel", conjunto_evaluado="val",
        clases=["fondo", "vaso"], features=["intensidad"] if esp == "intensidad" else nombres,
        n_features=1 if esp == "intensidad" else len(nombres),
        escalado="StandardScaler por imagen" if esp != "intensidad" else "no",
        modelo=metodo, hiperparametros=dict(n_grupos=2, n_ajuste=N_AJUSTE,
                                            covarianza=("full" if esp == "intensidad" else "diag") if metodo == "GMM" else None),
        tratamiento_desbalance="no aplica",
        observaciones=f"Ajustado en cada imagen sin etiquetas ({esp}); grupo vaso = el de menor intensidad media.")
    registro.registrar(registro.filas_segmentacion(cfg_exp, por_imagen))
    t = me.resumir(por_imagen, metricas=("dice", "sensibilidad", "especificidad", "fraccion_predicha_vaso"))
    tot = t[t.grupo == "todas"].iloc[0]
    filas.append(dict(metodo=metodo, espacio=esp, dice=tot.dice_media, dice_desvio=tot.dice_desvio,
                      sensibilidad=tot.sensibilidad_media, especificidad=tot.especificidad_media,
                      fraccion_predicha_vaso=tot.fraccion_predicha_vaso_media))
    print(f"{metodo:8s} {esp:20s} Dice {tot.dice_media:.3f} ± {tot.dice_desvio:.3f}  Se {tot.sensibilidad_media:.3f}  "
          f"Sp {tot.especificidad_media:.3f}  vaso predicho {tot.fraccion_predicha_vaso_media:.1%}")
pd.DataFrame(filas).to_csv(SALIDA / "no_supervisado.csv", index=False)
