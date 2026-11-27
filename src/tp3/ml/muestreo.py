"""Construcción de (X, y) por píxel para ML clásico (Act. 3).

Por imagen se guardan dos muestras de píxeles dentro del FOV erosionado:

    balanceada  n_vaso píxeles de vaso + n_vaso de fondo; la mitad del fondo sale del
                anillo de 1 a 5 px alrededor de los vasos (bordes, vasos finos no
                anotados, la zona donde se equivoca el modelo) y la otra mitad del resto.
                Se usa para ENTRENAR: compensa el desbalance ~1:10 sin pesos de clase.
    natural     n_natural píxeles al azar, con la proporción real de vaso. Se usa para
                comparar modelos e hiperparámetros con AUC-PR en VALIDACIÓN, en las
                condiciones en que se aplicará el modelo.

Consecuencia del muestreo balanceado: la probabilidad queda calibrada a un prior
50/50, por eso el umbral final se elige en validación (tp3.postproceso).

Las muestras se guardan en data/procesado/f<factor>/act3/<id>.npz (no versionado,
regenerable) junto con las coordenadas de cada píxel, para poder entrenar con
cualquier subconjunto de imágenes sin recalcular las features.
"""

import hashlib
import json

import numpy as np
from scipy import ndimage as ndi

from tp3 import preproceso as pp

from . import features

PARAMETROS = dict(n_vaso_por_imagen=2000, fraccion_fondo_cerca=0.5, anillo_px=(1, 5),
                  n_natural_por_imagen=20000, semilla=42)


def carpeta(p_preproceso):
    return pp.carpeta_cache(p_preproceso) / "act3"


def huella(p_preproceso, parametros=PARAMETROS):
    texto = json.dumps(dict(preproceso=pp.hash_config(p_preproceso), muestreo=parametros,
                            features=features.nombres_features()), sort_keys=True)
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


def _semilla(id_imagen, base):
    return base + int(hashlib.md5(id_imagen.encode()).hexdigest()[:6], 16)


def _dilatar(m, k):
    # En scipy, iterations=0 significa "hasta que no cambie": por eso el caso k <= 0 va aparte.
    return m if k <= 0 else ndi.binary_dilation(m, iterations=int(k))


def indices_balanceados(gt, fov_m, n_vaso, frac_cerca, anillo, rng):
    """Índices planos: n vaso + n fondo (frac_cerca del fondo en el anillo alrededor de los vasos)."""
    vaso = np.flatnonzero(gt & fov_m)
    desde, hasta = anillo
    cerca = _dilatar(gt, hasta) & ~_dilatar(gt, desde - 1)
    anillo_idx = np.flatnonzero(cerca & fov_m & ~gt)
    resto_idx = np.flatnonzero(fov_m & ~gt & ~cerca)
    n_v = min(n_vaso, vaso.size)
    n_c = min(int(round(n_v * frac_cerca)), anillo_idx.size)
    n_r = min(n_v - n_c, resto_idx.size)
    return np.concatenate([rng.choice(vaso, n_v, replace=False),
                           rng.choice(anillo_idx, n_c, replace=False),
                           rng.choice(resto_idx, n_r, replace=False)])


def muestrear_imagen(id_imagen, cfg=None, parametros=PARAMETROS):
    """Calcula las features de una imagen y extrae sus dos muestras. Devuelve dict de arrays."""
    cfg = cfg or pp.leer_config()
    p = cfg["parametros"]
    r = pp.cargar_preprocesada(id_imagen, cfg)
    stack, nombres = features.calcular_stack(r["img"], r["fov"])
    fov_m = pp.erosionar_fov(r["fov"], p["erosion_fov_muestreo_px"])
    rng = np.random.default_rng(_semilla(id_imagen, parametros["semilla"]))
    ib = indices_balanceados(r["gt"], fov_m, parametros["n_vaso_por_imagen"],
                             parametros["fraccion_fondo_cerca"], parametros["anillo_px"], rng)
    dentro = np.flatnonzero(fov_m)
    inat = rng.choice(dentro, min(parametros["n_natural_por_imagen"], dentro.size), replace=False)
    plano = stack.reshape(-1, stack.shape[-1])
    gt = r["gt"].ravel()
    return dict(X_bal=plano[ib], y_bal=gt[ib].astype(np.uint8), idx_bal=ib.astype(np.int64),
                X_nat=plano[inat], y_nat=gt[inat].astype(np.uint8), idx_nat=inat.astype(np.int64),
                forma=np.array(r["gt"].shape), nombres=np.array(nombres))


def ruta_muestra(id_imagen, cfg=None):
    cfg = cfg or pp.leer_config()
    return carpeta(cfg["parametros"]) / f"{id_imagen}.npz"


def guardar_muestra(id_imagen, cfg=None):
    cfg = cfg or pp.leer_config()
    d = muestrear_imagen(id_imagen, cfg)
    ruta = ruta_muestra(id_imagen, cfg)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, huella=huella(cfg["parametros"]), **d)
    return ruta


def muestra_vigente(id_imagen, cfg=None):
    ruta = ruta_muestra(id_imagen, cfg)
    if not ruta.exists():
        return False
    with np.load(ruta) as z:
        return str(z["huella"]) == huella((cfg or pp.leer_config())["parametros"])


def cargar_muestras(ids, tipo="bal", cfg=None, n_max_por_imagen=None, semilla=0):
    """Concatena las muestras de varias imágenes. Devuelve (X, y, grupo_imagen, nombres).

    tipo 'bal' (entrenamiento) o 'nat' (evaluación). Si falta la muestra de una
    imagen o es de otra configuración, se calcula en el momento.
    `n_max_por_imagen`: submuestrea estratificado por clase (para k-NN y SVM, o
    para la curva de anotación).
    """
    cfg = cfg or pp.leer_config()
    Xs, ys, gs, nombres = [], [], [], None
    rng = np.random.default_rng(semilla)
    for i in ids:
        if not muestra_vigente(i, cfg):
            guardar_muestra(i, cfg)
        with np.load(ruta_muestra(i, cfg)) as z:
            X, y = z[f"X_{tipo}"], z[f"y_{tipo}"]
            nombres = list(z["nombres"])
        if n_max_por_imagen and len(y) > n_max_por_imagen:
            sel = _estratificado(y, n_max_por_imagen, rng)
            X, y = X[sel], y[sel]
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), i))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), nombres


def _estratificado(y, n, rng):
    """n índices conservando la proporción de clases de y."""
    sel = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = max(1, int(round(n * idx.size / y.size)))
        sel.append(rng.choice(idx, min(k, idx.size), replace=False))
    return np.concatenate(sel)
