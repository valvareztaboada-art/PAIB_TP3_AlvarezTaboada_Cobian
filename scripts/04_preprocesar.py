"""Act. 1: genera las imágenes preprocesadas según config/preproceso.json.

Escribe en data/procesado/f<factor>/ (no versionado; se regenera igual en cada máquina):
    <id>_img.tif   canal elegido, submuestreado, normalizado en el FOV, float32 [0, 1]
    <id>_gt.png    gold standard submuestreado (0/255)
    <id>_fov.png   máscara del FOV submuestreada (0/255)
    <id>_rgb.png   color submuestreado, para visualizar y para la clasificación
    indice.json    configuración usada (hash) y normalización por imagen

Y en resultados/act1/desbalance.csv: proporción de vaso dentro del FOV por imagen
a la resolución de trabajo (la que ven los modelos).

No hace falta correrlo a mano: `pixi run datos` lo incluye, y cada imagen que
falte se genera sola al pedirla. Sirve para regenerar todo de una vez.

Uso: pixi run preprocesar            (sólo las que falten o estén desactualizadas)
     pixi run preprocesar --forzar   (todas)
"""
import _path  # noqa: F401

import sys
import time

import pandas as pd

from tp3 import datos, preproceso as pp, rutas, splits

FORZAR = "--forzar" in sys.argv


def generar(forzar=FORZAR):
    cfg = pp.leer_config()
    p = cfg["parametros"]
    t0 = time.time()

    def progreso(n, total, i, r):
        estado = "ya estaba" if r is None else f"{r['img'].shape}"
        print(f"[{n:2d}/{total}] {i:6s} {estado}", flush=True)

    generadas = pp.generar_cache(cfg, forzar=forzar, progreso=progreso)
    print(f"\nCaché: {pp.carpeta_cache(p)}  (hash {pp.hash_config(p)}; "
          f"{len(generadas)} generadas en {time.time() - t0:.0f} s)")
    escribir_desbalance(cfg)


def escribir_desbalance(cfg):
    p = cfg["parametros"]
    split = splits.leer_split()
    filas = []
    for i in datos.listar_ids():
        r = pp.cargar_preprocesada(i, cfg)
        fov_m = pp.erosionar_fov(r["fov"], p["erosion_fov_muestreo_px"])
        n_fov, n_vaso = int(r["fov"].sum()), int(r["gt"].sum())
        filas.append(
            dict(
                imagen_id=i,
                grupo=datos.grupo_de(i),
                conjunto=splits.conjunto_de(i, split),
                fold=splits.fold_de(i, split),
                alto=r["img"].shape[0],
                ancho=r["img"].shape[1],
                fov_px=n_fov,
                vaso_px=n_vaso,
                fondo_px=n_fov - n_vaso,
                fraccion_vaso_fov=n_vaso / n_fov,
                razon_fondo_vaso=(n_fov - n_vaso) / n_vaso,
                fov_muestreo_px=int(fov_m.sum()),
                fraccion_vaso_fov_muestreo=float((r["gt"] & fov_m).sum() / fov_m.sum()),
            )
        )
    df = pd.DataFrame(filas)
    salida = rutas.RESULTADOS / "act1"
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida / "desbalance.csv", index=False)
    print("\nProporción de vaso dentro del FOV a la resolución de trabajo:")
    print(df.groupby("grupo")["fraccion_vaso_fov"].agg(["mean", "std", "min", "max"]).round(4).to_string())
    print(f"\nGlobal: {df['fraccion_vaso_fov'].mean():.2%}  ->  ~1 vaso cada {df['razon_fondo_vaso'].mean():.1f} de fondo")


if __name__ == "__main__":
    generar()
