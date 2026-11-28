"""Act. 4, paso 1: máscaras de vasos predichas fuera de fold (ver tp3.ml.mascaras_oof).

Reentrena el Random Forest de la Act. 3 para los folds 1-4 de desarrollo (el del fold 0 es el
modelo final, que se reutiliza) y predice cada imagen con el modelo que no la vio. Las de test
se predicen con el modelo final, pero sus métricas NO se calculan acá (quedan para la Act. 7).

Salidas: resultados/act4/mascaras_oof/*.png, resultados/act4/segmentacion_oof.csv (métricas por
imagen de desarrollo) y filas en el CSV de experimentos.
Uso: pixi run act4-mascaras   (~25 min)
"""
import _path  # noqa: F401

import time

import pandas as pd

from tp3 import datos, metricas as me, postproceso as po, preproceso as pp, registro, rutas, splits
from tp3.ml import features, mascaras_oof as oof, segmentacion as sg

SALIDA = rutas.RESULTADOS / "act4"
SALIDA.mkdir(parents=True, exist_ok=True)
cfg = pp.leer_config()
s = splits.leer_split()
hiper, limpieza, meta = oof.parametros_base()
print(f"Random Forest {hiper}; umbral y limpieza fijos de la Act. 3: {limpieza}")

filas, t0 = [], time.time()
for nombre, (entrenamiento, a_predecir) in oof.plan(s).items():
    if nombre == oof.MODELO_BASE:
        modelo, _ = sg.cargar(nombre)
    else:
        modelo = oof.entrenar(entrenamiento, hiper, cfg)
    print(f"\n== {nombre}: entrenado con {len(entrenamiento)} imágenes; predice {len(a_predecir)}  "
          f"({time.time() - t0:.0f} s)", flush=True)
    for i in a_predecir:
        r = pp.cargar_preprocesada(i, cfg)
        stack, _ = features.calcular_stack(r["img"], r["fov"])
        prob, t = sg.predecir_desde_stack(modelo, stack, r["fov"])
        mascara = po.postprocesar(prob, r["fov"], **limpieza)
        oof.guardar_prediccion(i, prob, mascara, cfg)
        if i in s["test"]:
            print(f"  {i} (test: sólo se guarda la máscara)", flush=True)
            continue
        m = me.metricas_segmentacion(mascara, r["gt"], r["fov"])
        filas.append(dict(imagen_id=i, grupo=datos.grupo_de(i), fold=splits.fold_de(i, s), modelo_segmentador=nombre,
                          **m))
        print(f"  {i}  Dice {m['dice']:.3f}  ({t:.0f} s)", flush=True)

tabla = pd.DataFrame(filas)
tabla.to_csv(SALIDA / "segmentacion_oof.csv", index=False)
print("\nDice fuera de fold por grupo:\n", tabla.groupby("grupo").dice.agg(["mean", "std"]).round(3))
print(f"Todas: {tabla.dice.mean():.3f} ± {tabla.dice.std():.3f}")

cfg_exp = registro.config(
    tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel",
    conjunto_evaluado="desarrollo, fuera de fold (5 folds)", clases=["fondo", "vaso"],
    preproceso=cfg["parametros"], features=features.nombres_features(), n_features=41, escalado="ninguno",
    seleccion_features="ninguna", modelo="Random Forest", hiperparametros=hiper, umbral=limpieza["umbral"],
    postproceso=limpieza, tratamiento_desbalance="muestreo balanceado 1:1",
    observaciones="Act. 4: máscaras fuera de fold para los descriptores vasculares predichos. Cada imagen la "
                  "predice un RF entrenado con los otros 4 folds de desarrollo.")
registro.registrar(registro.filas_segmentacion(cfg_exp, filas))
print(f"\n-> {SALIDA / 'segmentacion_oof.csv'}, {oof.CARPETA_MASCARAS}  ({time.time() - t0:.0f} s)")
