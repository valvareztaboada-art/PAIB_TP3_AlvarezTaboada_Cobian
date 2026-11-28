"""CSV acumulativo de experimentos: resultados/resultados_tp3.csv.

Una fila por experimento × imagen evaluada, más filas `imagen_id = AGREGADO`
con la media (y el desvío) de todas las imágenes y de cada grupo diagnóstico.
Un experimento es una combinación de tarea, modelo, configuración y conjunto
evaluado; su `experimento_id` es un hash de esa configuración, así que repetir
el mismo experimento da el mismo id (con otra fecha).

Las columnas son las que pide la consigna (ver COLUMNAS). Las que no aplican
quedan vacías (p. ej. los campos de Deep Learning en un Random Forest). Los
valores compuestos (diccionarios, listas) se guardan como JSON.

Uso típico:

    cfg = registro.config(tarea="segmentacion", enfoque="ML clasico", modelo="RandomForest",
                          hiperparametros=dict(n_estimators=300), conjunto_evaluado="val", ...)
    filas = registro.filas_segmentacion(cfg, metricas_por_imagen)
    registro.registrar(filas)
"""

import csv
import hashlib
import json
import platform
from datetime import datetime

import numpy as np

from . import rutas

COLUMNAS = [
    # identificación
    "experimento_id", "fecha",
    # datos evaluados
    "base_datos", "imagen_id", "grupo", "version", "degradacion",
    # tarea
    "tarea", "enfoque", "unidad_muestra", "conjunto_evaluado",
    "clases", "n_por_clase_train", "n_por_clase_val", "n_por_clase_test",
    # división
    "esquema_split", "hash_split", "semilla",
    # preprocesamiento
    "hash_preproceso", "preproceso",
    # features (ML clásico)
    "features", "n_features", "escalado", "seleccion_features", "n_componentes_pca",
    # modelo
    "modelo", "hiperparametros",
    # Deep Learning
    "arquitectura", "pesos_preentrenados", "n_parametros", "tamano_parche", "augmentation",
    "perdida", "ponderaciones_perdida", "optimizador", "learning_rate", "batch_size",
    "epocas_entrenadas", "epoca_seleccionada",
    # desbalance y salida
    "tratamiento_desbalance", "umbral", "postproceso",
    # métricas de segmentación (por imagen; en AGREGADO, la media entre imágenes)
    "dice", "dice_desvio", "iou", "iou_desvio", "sensibilidad", "sensibilidad_desvio",
    "especificidad", "especificidad_desvio", "precision", "accuracy", "auc_roc", "auc_pr",
    # métricas de clasificación
    "accuracy_balanceada", "f1_macro", "metricas_por_clase", "matriz_confusion",
    # otras métricas (estructura vascular, folds, etc.)
    "metricas_extra",
    # costo y contexto
    "tiempo_entrenamiento_s", "tiempo_inferencia_s", "hardware", "observaciones",
]
# Campos que no forman parte de la identidad del experimento.
_NO_IDENTIDAD = {
    "experimento_id", "fecha", "imagen_id", "grupo", "hardware", "observaciones",
    "tiempo_entrenamiento_s", "tiempo_inferencia_s", "metricas_extra", "matriz_confusion",
    "metricas_por_clase", "n_por_clase_test",
} | {c for c in COLUMNAS if c in ("dice", "iou", "sensibilidad", "especificidad", "precision", "accuracy",
                                  "auc_roc", "auc_pr", "accuracy_balanceada", "f1_macro")
     or c.endswith("_desvio")}
METRICAS_AGREGABLES = ("dice", "iou", "sensibilidad", "especificidad", "precision", "accuracy", "auc_roc", "auc_pr")


def hardware():
    """CPU, sistema y GPU (si PyTorch la ve)."""
    partes = [platform.platform(), platform.processor() or platform.machine()]
    try:
        import torch

        partes.append(f"GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "sin GPU")
    except ImportError:
        pass
    return " | ".join(p for p in partes if p)


def campos_automaticos():
    """Lo que se deduce del proyecto: split, semilla, preproceso, hardware y fecha."""
    from . import preproceso as pp, splits

    campos = dict(base_datos="HRF (subconjunto de segmentación)", fecha=datetime.now().isoformat(timespec="seconds"),
                  hardware=hardware(), version="original")  # Act. 8: "degradada" o "corregida"
    try:
        s = splits.leer_split()
        campos.update(hash_split=s["hash"], semilla=s["semilla"],
                      esquema_split=dict(test=s["test"], folds=s["folds"],
                                         segmentacion=dict(train=s["segmentacion"]["train"],
                                                           val=s["segmentacion"]["val"])))
    except FileNotFoundError:
        pass
    try:
        p = pp.leer_config()["parametros"]
        campos.update(hash_preproceso=pp.hash_config(p), preproceso=p)
    except FileNotFoundError:
        pass
    return campos


def config(**campos):
    """Configuración de un experimento: campos automáticos + los dados (que tienen prioridad)."""
    _validar_columnas(campos)
    cfg = {**campos_automaticos(), **campos}
    cfg["experimento_id"] = experimento_id(cfg)
    return cfg


def experimento_id(cfg):
    ident = {k: v for k, v in cfg.items() if k not in _NO_IDENTIDAD}
    texto = json.dumps(ident, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


def _validar_columnas(campos):
    desconocidas = set(campos) - set(COLUMNAS)
    if desconocidas:
        raise ValueError(f"Columnas desconocidas para el CSV de experimentos: {sorted(desconocidas)}")


def _celda(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if isinstance(v, np.generic):
        return v.item()
    return v


def _conteos_por_clase(metricas):
    """{'fondo': n, 'vaso': n} evaluados, desde tp/fn/fp/tn de una o varias imágenes."""
    ms = [m for m in metricas if all(k in m for k in ("tp", "fn", "fp", "tn"))]
    if not ms:
        return None
    return dict(fondo=int(sum(m["fp"] + m["tn"] for m in ms)), vaso=int(sum(m["tp"] + m["fn"] for m in ms)))


def completar_segmentacion(cfg, por_imagen):
    cfg = dict(cfg)
    campo = "n_por_clase_test" if "test" in str(cfg.get("conjunto_evaluado", "")).lower() else "n_por_clase_val"
    if not cfg.get(campo):
        n = _conteos_por_clase(por_imagen)
        if n:
            cfg[campo] = n
    if not cfg.get("postproceso") and cfg.get("umbral") not in (None, ""):
        cfg["postproceso"] = dict(umbral=cfg["umbral"], limpieza="ninguna")
    return cfg


def filas_segmentacion(cfg, por_imagen, grupos=True):
    """Filas del CSV para un experimento de segmentación.

    `por_imagen`: lista de dicts con imagen_id, grupo y métricas (salida de
    metricas.metricas_segmentacion más imagen_id/grupo; claves extra van a metricas_extra).
    Agrega filas AGREGADO con media y desvío entre imágenes: grupo 'todos' y, si
    `grupos`, una por grupo diagnóstico.

    Si la configuración no trae los píxeles evaluados por clase, se completan con los conteos
    TP/FN/FP/TN (n_por_clase_test si el conjunto evaluado es test, n_por_clase_val si no), y un
    umbral sin limpieza queda registrado como postproceso. No cambian el experimento_id.
    """
    cfg = completar_segmentacion(cfg, por_imagen)
    filas = []
    for m in por_imagen:
        fila = dict(cfg)
        fila.update(imagen_id=m["imagen_id"], grupo=m.get("grupo", ""))
        fila.update({k: m[k] for k in METRICAS_AGREGABLES if k in m})
        extra = {k: v for k, v in m.items() if k not in fila and k not in ("imagen_id", "grupo")}
        if extra:
            fila["metricas_extra"] = extra
        filas.append(fila)
    conjuntos = [("todos", por_imagen)]
    if grupos:
        nombres = sorted({m.get("grupo", "") for m in por_imagen} - {""})
        conjuntos += [(g, [m for m in por_imagen if m.get("grupo") == g]) for g in nombres]
    for nombre, ms in conjuntos:
        if not ms:
            continue
        fila = dict(cfg, imagen_id="AGREGADO", grupo=nombre)
        for k in METRICAS_AGREGABLES:
            vals = [m[k] for m in ms if k in m and m[k] is not None and not np.isnan(m[k])]
            if vals:
                fila[k] = float(np.mean(vals))
                if f"{k}_desvio" in COLUMNAS:
                    fila[f"{k}_desvio"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        fila["metricas_extra"] = dict(n_imagenes=len(ms), **(fila.get("metricas_extra") or {}))
        filas.append(fila)
    return filas


def filas_clasificacion(cfg, metricas, imagenes=None):
    """Fila AGREGADO de un experimento de clasificación (+ una por imagen si se dan predicciones).

    `metricas`: salida de metricas.metricas_clasificacion (más claves extra, p. ej. folds).
    `imagenes`: lista opcional de dicts con imagen_id, grupo, prediccion, probabilidades.
    """
    filas = []
    for im in imagenes or []:
        filas.append(dict(cfg, imagen_id=im["imagen_id"], grupo=im.get("grupo", ""),
                          metricas_extra={k: v for k, v in im.items() if k not in ("imagen_id", "grupo")}))
    base = {"matriz", "por_clase", "accuracy", "accuracy_balanceada", "f1_macro", "clases"}
    filas.append(dict(
        cfg, imagen_id="AGREGADO", grupo="todos",
        accuracy=metricas.get("accuracy"), accuracy_balanceada=metricas.get("accuracy_balanceada"),
        f1_macro=metricas.get("f1_macro"), metricas_por_clase=metricas.get("por_clase"),
        matriz_confusion=dict(clases=metricas.get("clases"), filas_real_columnas_predicho=metricas.get("matriz")),
        metricas_extra={k: v for k, v in metricas.items() if k not in base} or None,
    ))
    return filas


def registrar(filas, ruta=None):
    """Agrega filas al CSV.

    Si un experimento con el mismo `experimento_id` ya estaba registrado (se volvió
    a correr con la misma configuración), sus filas anteriores se reemplazan por
    las nuevas: el CSV tiene una versión por experimento, con la fecha de la última
    corrida. Si el archivo tiene otras columnas (versión anterior), se reescribe con todas.
    """
    ruta = ruta or rutas.CSV_RESULTADOS
    filas = [filas] if isinstance(filas, dict) else list(filas)
    for f in filas:
        _validar_columnas(f)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    existentes, cabecera = [], None
    if ruta.exists() and ruta.stat().st_size:
        with open(ruta, newline="", encoding="utf-8-sig") as fh:
            lector = csv.DictReader(fh)
            cabecera = lector.fieldnames
            existentes = list(lector)
    nuevas = [{c: _celda(f.get(c)) for c in COLUMNAS} for f in filas]
    ids_nuevos = {str(f["experimento_id"]) for f in nuevas if f.get("experimento_id")}
    previas = [f for f in existentes if f.get("experimento_id") not in ids_nuevos]
    if cabecera == COLUMNAS and len(previas) == len(existentes):
        with open(ruta, "a", newline="", encoding="utf-8-sig") as fh:
            csv.DictWriter(fh, fieldnames=COLUMNAS).writerows(nuevas)
    else:
        columnas = COLUMNAS + [c for c in (cabecera or []) if c not in COLUMNAS]
        temporal = ruta.with_suffix(".tmp")
        with open(temporal, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=columnas)
            w.writeheader()
            w.writerows(previas + nuevas)
        temporal.replace(ruta)
    return ruta


def quitar(condicion, ruta=None):
    """Borra las filas para las que condicion(fila: dict de texto) es verdadera. Devuelve cuántas.

    Para limpiar corridas anteriores de un script cuando cambia la identidad de sus experimentos.
    """
    ruta = ruta or rutas.CSV_RESULTADOS
    if not ruta.exists() or not ruta.stat().st_size:
        return 0
    with open(ruta, newline="", encoding="utf-8-sig") as fh:
        lector = csv.DictReader(fh)
        cabecera, filas = lector.fieldnames, list(lector)
    quedan = [f for f in filas if not condicion(f)]
    if len(quedan) < len(filas):
        temporal = ruta.with_suffix(".tmp")
        with open(temporal, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cabecera)
            w.writeheader()
            w.writerows(quedan)
        temporal.replace(ruta)
    return len(filas) - len(quedan)


def leer(ruta=None):
    import pandas as pd

    ruta = ruta or rutas.CSV_RESULTADOS
    return pd.read_csv(ruta, encoding="utf-8-sig") if ruta.exists() else pd.DataFrame(columns=COLUMNAS)
