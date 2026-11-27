"""Act. 1: genera las imágenes preprocesadas según config/preproceso.json.

Escribe en data/procesado/f<factor>/ (no versionado; se regenera igual en cada máquina):
    <id>_img.tif   canal elegido, submuestreado, normalizado en el FOV, float32 [0, 1]
    <id>_gt.png    gold standard submuestreado (0/255)
    <id>_fov.png   máscara del FOV submuestreada (0/255)
    <id>_rgb.png   color submuestreado, para visualizar y para la clasificación
    indice.json    configuración usada (hash) y normalización por imagen

Y en resultados/act1/desbalance.csv: proporción de vaso dentro del FOV por imagen
a la resolución de trabajo (la que ven los modelos).

Uso: pixi run preprocesar
"""
import _path  # noqa: F401

import json
import time

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from tp3 import datos, preproceso as pp, rutas, splits

cfg = pp.leer_config()
p = cfg["parametros"]
carpeta = pp.carpeta_cache(p)
carpeta.mkdir(parents=True, exist_ok=True)
split = splits.leer_split()

indice, filas = {}, []
t0 = time.time()
ids = datos.listar_ids()
for n, i in enumerate(ids, 1):
    r = pp.preparar(i, p)
    rc = pp.rutas_cache(i, p)
    tifffile.imwrite(rc["img"], r["img"], compression="zlib")
    Image.fromarray(r["gt"].astype(np.uint8) * 255).save(rc["gt"])
    Image.fromarray(r["fov"].astype(np.uint8) * 255).save(rc["fov"])
    Image.fromarray(r["rgb"]).save(rc["rgb"])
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
    indice[i] = dict(percentil_bajo=r["normalizacion"][0], percentil_alto=r["normalizacion"][1])
    print(f"[{n:2d}/{len(ids)}] {i:6s} {r['img'].shape}  vaso/FOV {n_vaso / n_fov:6.2%}", flush=True)

(carpeta / "indice.json").write_text(
    json.dumps(
        dict(hash_config=pp.hash_config(p), parametros=p, normalizacion_por_imagen=indice),
        indent=1, ensure_ascii=False,
    ),
    encoding="utf-8",
)
df = pd.DataFrame(filas)
salida = rutas.RESULTADOS / "act1"
salida.mkdir(parents=True, exist_ok=True)
df.to_csv(salida / "desbalance.csv", index=False)

print(f"\nCaché: {carpeta}  (hash {pp.hash_config(p)}, {time.time() - t0:.0f} s)")
print("\nProporción de vaso dentro del FOV a la resolución de trabajo:")
print(df.groupby("grupo")["fraccion_vaso_fov"].agg(["mean", "std", "min", "max"]).round(4).to_string())
print(f"\nGlobal: {df['fraccion_vaso_fov'].mean():.2%}  ->  ~1 vaso cada {df['razon_fondo_vaso'].mean():.1f} de fondo")
