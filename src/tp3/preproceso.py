"""Preprocesamiento común de HRF (Act. 1). Lo usan ML clásico y Deep Learning.

Orden de las operaciones (config/preproceso.json):

    1. canal       verde (mayor contraste vaso/fondo; ver resultados/act1)
    2. submuestreo factor f, promedio por área (anti-aliasing)
                   gold standard: fracción de vaso por píxel >= umbral
                   FOV: vecino más cercano
    3. normalización por imagen dentro del FOV: percentiles p_bajo-p_alto -> [0, 1]
    4. relleno     fuera del FOV se copia el valor del píxel del FOV más cercano,
                   para que los filtros no respondan al borde negro del campo

El submuestreo va antes que la normalización: los percentiles se calculan sobre
la imagen que efectivamente ven los modelos. La corrección de fondo y CLAHE no se
aplican acá: son opciones que se eligen en validación (Act. 3) sobre esta salida.

Las métricas se calculan dentro del FOV sin erosionar; la erosión
(`erosion_fov_muestreo_px`) sólo restringe dónde se muestrean píxeles de
entrenamiento, para no aprender la respuesta de los filtros al borde del campo.
"""

import hashlib
import json

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import datos, rutas

CANALES = {"rojo": 0, "verde": 1, "azul": 2}

# Valores por defecto; la versión vigente es la de config/preproceso.json.
POR_DEFECTO = dict(
    canal="verde",
    factor=2,
    umbral_gt=0.5,
    percentiles=[1.0, 99.0],
    relleno_fuera_fov="vecino_mas_cercano",
    erosion_fov_muestreo_px=3,
)


# ------------------------------------------------------------------
# Operaciones
# ------------------------------------------------------------------

def canal(rgb, nombre):
    """Canal R, G o B como float; 'gris' = luminancia 0.299R + 0.587G + 0.114B."""
    rgb = np.asarray(rgb)
    if nombre == "gris":
        return rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return rgb[..., CANALES[nombre]].astype(np.float32)


def forma_submuestreada(forma, factor):
    alto, ancho = forma[:2]
    return int(round(alto / factor)), int(round(ancho / factor))


def submuestrear_imagen(img, factor):
    """Promedio por área (cv2.INTER_AREA): cada píxel nuevo es la media de los que cubre."""
    if factor == 1:
        return np.asarray(img, np.float32)
    alto, ancho = forma_submuestreada(img.shape, factor)
    return cv2.resize(np.asarray(img, np.float32), (ancho, alto), interpolation=cv2.INTER_AREA)


def submuestrear_mascara(mascara, factor, umbral=0.5):
    """Fracción de área cubierta por la máscara en cada píxel nuevo, umbralizada."""
    if factor == 1:
        return np.asarray(mascara, bool)
    return submuestrear_imagen(np.asarray(mascara, np.float32), factor) >= umbral


def submuestrear_fov(fov, factor):
    if factor == 1:
        return np.asarray(fov, bool)
    alto, ancho = forma_submuestreada(fov.shape, factor)
    return cv2.resize(np.asarray(fov, np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST) > 0


def normalizar(img, fov, percentiles=(1.0, 99.0)):
    """Lleva los percentiles dentro del FOV a 0 y 1 y recorta. Devuelve (img, (lo, hi))."""
    lo, hi = np.percentile(img[fov], percentiles)
    if hi <= lo:
        raise ValueError("Percentiles iguales dentro del FOV: imagen sin contraste.")
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32), (float(lo), float(hi))


def rellenar_fuera_fov(img, fov):
    """Cada píxel fuera del FOV toma el valor del píxel del FOV más cercano."""
    _, (filas, cols) = ndi.distance_transform_edt(~fov, return_indices=True)
    return img[filas, cols]


def erosionar_fov(fov, radio):
    if radio <= 0:
        return fov
    return ndi.binary_erosion(fov, structure=np.ones((3, 3), bool), iterations=int(radio))


# ------------------------------------------------------------------
# Preprocesamiento del TP1 como opción (se decide en validación)
# ------------------------------------------------------------------
#
# Parámetros del TP1 (Retina6) medidos a la escala del pool (≈ HRF nativo / 3,5),
# llevados a la resolución de trabajo (×2): factor 3,5 / 2 = 1,75.
PARAMETROS_TP1 = dict(sigma_fondo_px=105, modo_fondo="Resta", mosaico_clahe_px=112, limite_clahe=0.01)
VARIANTES_TP1 = ("sin preproceso TP1", "corrección de fondo", "CLAHE", "corrección de fondo + CLAHE")


def aplicar_tp1(img, fov, variante, parametros=PARAMETROS_TP1):
    """Aplica corrección de fondo y/o CLAHE del TP1 a la imagen preprocesada y vuelve a normalizar.

    Orden (como en el TP1): fondo antes que CLAHE, porque realzar primero amplifica el propio
    gradiente de iluminación. Después se renormaliza por percentiles dentro del FOV y se
    rellena fuera del FOV, igual que la imagen base.
    """
    from tp1 import core

    if variante == VARIANTES_TP1[0]:
        return img
    out = np.asarray(img, np.float64)
    if "fondo" in variante:
        out, _ = core.fondo_kernel_grande(out, sigma=parametros["sigma_fondo_px"], modo=parametros["modo_fondo"])
    if "CLAHE" in variante:
        out = core.realce_clahe(out, tamano_mosaico=parametros["mosaico_clahe_px"],
                                limite_contraste=parametros["limite_clahe"])
    out, _ = normalizar(out, fov, POR_DEFECTO["percentiles"])
    return rellenar_fuera_fov(out, fov).astype(np.float32)


# ------------------------------------------------------------------
# Configuración
# ------------------------------------------------------------------

def leer_config(ruta=None):
    ruta = ruta or rutas.PREPROCESO
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}: la escribe la Act. 1 (ver resultados/act1/resumen.md).")
    cfg = json.loads(ruta.read_text(encoding="utf-8"))
    faltan = set(POR_DEFECTO) - set(cfg["parametros"])
    if faltan:
        raise ValueError(f"preproceso.json incompleto: faltan {sorted(faltan)}")
    return cfg


def hash_config(parametros):
    """Huella de los parámetros: va al índice de la caché y al CSV de experimentos."""
    texto = json.dumps({k: parametros[k] for k in sorted(POR_DEFECTO)}, sort_keys=True)
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


def carpeta_cache(parametros):
    return rutas.PROCESADO / f"f{parametros['factor']:g}"


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

def preparar(id_imagen, parametros):
    """Imagen preprocesada, gold standard y FOV a la resolución de trabajo.

    Devuelve dict(img float32 [0,1] con relleno fuera del FOV, gt bool, fov bool,
    rgb uint8 submuestreado, normalizacion=(lo, hi)).
    """
    rgb, gt, fov = datos.cargar(id_imagen)
    f = parametros["factor"]
    c = submuestrear_imagen(canal(rgb, parametros["canal"]), f)
    gt_f = submuestrear_mascara(gt, f, parametros["umbral_gt"])
    fov_f = submuestrear_fov(fov, f)
    img, lohi = normalizar(c, fov_f, parametros["percentiles"])
    img = rellenar_fuera_fov(img, fov_f)
    rgb_f = np.stack([submuestrear_imagen(rgb[..., k], f) for k in range(3)], -1)
    return dict(
        img=img.astype(np.float32),
        gt=gt_f & fov_f,
        fov=fov_f,
        rgb=np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8),
        normalizacion=lohi,
    )


def rutas_cache(id_imagen, parametros):
    c = carpeta_cache(parametros)
    return dict(
        img=c / f"{id_imagen}_img.tif",
        gt=c / f"{id_imagen}_gt.png",
        fov=c / f"{id_imagen}_fov.png",
        rgb=c / f"{id_imagen}_rgb.png",
    )


# ------------------------------------------------------------------
# Caché en disco (data/procesado/f<factor>/), regenerable
# ------------------------------------------------------------------
#
# indice.json guarda el hash de la configuración con que se generó cada imagen.
# Si la configuración cambia, o falta una imagen, se regenera sola al pedirla:
# nadie tiene que acordarse de correr el preprocesamiento.

def _ruta_indice(parametros):
    return carpeta_cache(parametros) / "indice.json"


def _indice_vigente(parametros):
    """Índice de la caché si corresponde a esta configuración; si no, uno vacío."""
    ruta, h = _ruta_indice(parametros), hash_config(parametros)
    if ruta.exists():
        indice = json.loads(ruta.read_text(encoding="utf-8"))
        if indice.get("hash_config") == h:
            return indice
    return dict(hash_config=h, parametros=parametros, normalizacion_por_imagen={})


def _guardar_indice(parametros, indice):
    ruta = _ruta_indice(parametros)
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(indice, indent=1, ensure_ascii=False), encoding="utf-8")
    temporal.replace(ruta)  # escritura atómica: nunca queda un índice a medias


def guardar_en_cache(id_imagen, parametros, r, indice=None):
    """Escribe una imagen preprocesada y la registra en el índice."""
    import tifffile
    from PIL import Image

    carpeta_cache(parametros).mkdir(parents=True, exist_ok=True)
    rc = rutas_cache(id_imagen, parametros)
    tifffile.imwrite(rc["img"], r["img"], compression="zlib")
    Image.fromarray(r["gt"].astype(np.uint8) * 255).save(rc["gt"])
    Image.fromarray(r["fov"].astype(np.uint8) * 255).save(rc["fov"])
    Image.fromarray(r["rgb"]).save(rc["rgb"])
    indice = indice if indice is not None else _indice_vigente(parametros)
    lo, hi = r["normalizacion"]
    indice["normalizacion_por_imagen"][id_imagen] = dict(percentil_bajo=lo, percentil_alto=hi)
    _guardar_indice(parametros, indice)
    return indice


def en_cache(id_imagen, parametros, indice=None):
    indice = indice if indice is not None else _indice_vigente(parametros)
    return id_imagen in indice["normalizacion_por_imagen"] and all(
        q.exists() for q in rutas_cache(id_imagen, parametros).values()
    )


def cargar_preprocesada(id_imagen, cfg=None, generar=True):
    """Imagen preprocesada (img, gt, fov, rgb) con la configuración vigente.

    Si no está en data/procesado/, o se generó con otra configuración, se genera
    en el momento a partir de HRF (~1 s) y queda guardada. Con generar=False
    se exige que ya exista.
    """
    import tifffile
    from PIL import Image

    cfg = cfg or leer_config()
    p = cfg["parametros"]
    if not en_cache(id_imagen, p):
        if not generar:
            raise FileNotFoundError(f"{id_imagen} no está preprocesada con la configuración vigente.")
        r = preparar(id_imagen, p)
        guardar_en_cache(id_imagen, p, r)
        return {k: r[k] for k in ("img", "gt", "fov", "rgb")}
    rc = rutas_cache(id_imagen, p)
    leer = lambda q: np.asarray(Image.open(q))  # noqa: E731
    return dict(
        img=tifffile.imread(rc["img"]),
        gt=leer(rc["gt"]) > 0,
        fov=leer(rc["fov"]) > 0,
        rgb=leer(rc["rgb"]),
    )


def generar_cache(cfg=None, ids=None, forzar=False, progreso=None):
    """Preprocesa todas las imágenes (o `ids`). Sin `forzar`, saltea las que ya están vigentes.

    Devuelve {id: dict(img, gt, fov, rgb)} sólo de las imágenes generadas en esta llamada.
    """
    cfg = cfg or leer_config()
    p = cfg["parametros"]
    ids = ids or datos.listar_ids()
    indice = _indice_vigente(p)
    generadas = {}
    for n, i in enumerate(ids, 1):
        if not forzar and en_cache(i, p, indice):
            if progreso:
                progreso(n, len(ids), i, None)
            continue
        r = preparar(i, p)
        indice = guardar_en_cache(i, p, r, indice)
        generadas[i] = r
        if progreso:
            progreso(n, len(ids), i, r)
    return generadas
