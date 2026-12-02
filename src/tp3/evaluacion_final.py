"""Actividades 7 y 8. Usa configuraciones fijadas antes de mirar test."""
import csv
import hashlib
import json
from collections import Counter
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from tp2.data import read_image, sha256_file
from tp3 import datos, degradaciones as dg, descriptores, metricas as me
from tp3 import postproceso as po, preproceso as pp, registro, rutas, splits
from tp3.dl import cnn, unet
from tp3.dl.aprendizaje_seg import DEGRADADA, REFERENCIA, zonas
from tp3.dl.comun import REGISTRO_DL, escribir_json, leer_json
from tp3.ml import clasificacion as cl, features, muestreo, segmentacion as sg

RF = "ml_seg_rf"
SVM = "ml_clf_svm"
ACT7 = rutas.RESULTADOS / "act7"
ACT8 = rutas.RESULTADOS / "act8"


def _valores(m):
    return {k: m[k] for k in registro.COLUMNAS if k in m}


def _config_clasica(meta):
    """Recupera los campos de la corrida clásica que ya estaban en el CSV."""
    identificador = meta.get("experimento_id")
    if not identificador:
        return {}
    with open(rutas.CSV_RESULTADOS, encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["experimento_id"] != identificador:
                continue
            cfg = {}
            for k, v in _valores(fila).items():
                if not v or k in registro._NO_IDENTIDAD and k not in ("hardware", "tiempo_entrenamiento_s"):
                    continue
                try:
                    cfg[k] = json.loads(v)
                except json.JSONDecodeError:
                    cfg[k] = v
            return cfg
    return {}


def _cfg_test(meta, nombre, **kwargs):
    cfg = _valores(meta.get("registro", meta))
    if "registro" not in meta:
        cfg = {**_config_clasica(meta), **cfg}
    for clave in ("experimento_id", "fecha", "n_por_clase_test", "conjunto_evaluado"):
        cfg.pop(clave, None)
    hardware_train = cfg.pop("hardware", None)
    if hardware_train:
        cfg["hardware"] = f"Entrenamiento: {hardware_train} | Evaluación: {registro.hardware()}"
    cfg.update(modelo=nombre, conjunto_evaluado="test", **kwargs)
    return registro.config(**cfg)


def _calibrar(m, val):
    gts, fovs, probs = [], [], []
    for clave in val:
        r = pp.cargar_preprocesada(clave)
        p, _ = sg.predecir_mapa(m, r["img"], r["fov"])
        gts.append(r["gt"])
        fovs.append(r["fov"])
        probs.append(p)
    u, _ = po.elegir_umbral(probs, gts, fovs)
    params, grilla = po.elegir_limpieza(probs, gts, fovs, u, min_objetos=(0, 30, 100))
    filas = [dict(imagen_id=i, grupo=datos.grupo_de(i),
                  **me.metricas_segmentacion(po.postprocesar(p, f, **params), g, f))
             for i, p, g, f in zip(val, probs, gts, fovs)]
    return params, grilla, filas


def preparar_rf():
    s = splits.leer_split()
    val = s["segmentacion"]["val"]
    base, meta = sg.cargar(RF)
    rf = {len(s["segmentacion"]["train"]): (base, meta)}
    ruta_registro_rf = ACT7 / "rf_validacion_registro.csv"
    filas_guardadas = []
    if ruta_registro_rf.is_file():
        with open(ruta_registro_rf, encoding="utf-8-sig", newline="") as f:
            filas_guardadas = list(csv.DictReader(f))
    for k, ids in s["eficiencia_datos"].items():
        n = len(ids)
        if n in rf:
            continue
        clave = f"ml_seg_rf_n{k}"
        if (rutas.MODELOS / f"{clave}.json").exists() and (rutas.MODELOS / f"{clave}.joblib").exists():
            m, previo = sg.cargar(clave)
            if (previo.get("ids_train") == ids and previo.get("hash_split") == s["hash"]
                    and previo.get("hiperparametros") == meta["hiperparametros"]
                    and previo.get("hash_preproceso") == meta["hash_preproceso"]):
                filas = [f for f in filas_guardadas if f["experimento_id"] ==
                         previo.get("registro", {}).get("experimento_id")]
                if filas:
                    registro.registrar(filas)
                rf[n] = (m, previo)
                continue
        print(f"Preparando RF con {n} imágenes, sólo train/validación", flush=True)
        t = perf_counter()
        X, y, _, nombres = muestreo.cargar_muestras(ids, "bal")
        m = sg.construir("rf", **meta["hiperparametros"]).fit(X, y)
        t = perf_counter() - t
        params, grilla, filas = _calibrar(m, val)
        registro_rf = registro.config(
            tarea="segmentacion", modelo=clave, enfoque="ML clásico", unidad_muestra="pixel",
            conjunto_evaluado="validacion", clases=["fondo", "vaso"], features=nombres,
            n_features=len(nombres), escalado="ninguno", n_por_clase_train=dict(fondo=int((y==0).sum()),
                vaso=int((y==1).sum())), postproceso=params, umbral=params["umbral"],
            tratamiento_desbalance="muestreo balanceado de la Act. 3",
            hiperparametros={**meta["hiperparametros"], "ids_train": ids}, tiempo_entrenamiento_s=t)
        meta_n = dict(meta, postproceso=params, ids_train=ids, registro=registro_rf)
        grilla.to_csv(ACT7 / f"{clave}_limpieza_val.csv", index=False)
        sg.guardar(m, clave, meta_n)
        filas_registro = registro.filas_segmentacion(registro_rf, filas)
        registro.registrar(filas_registro, ruta_registro_rf)
        registro.registrar(filas_registro)
        rf[n] = (m, meta_n)
    return rf


def prob_dl(par, img, fov):
    m, meta = par
    return unet.predecir_mapa(m, img, fov, tam=meta["tam"], paso=meta["paso"], lote=12)


def pool_items():
    return leer_json(rutas.POOL / "manifest.json")["images"]


def cargar_pool_item(item):
    ruta = rutas.POOL / item["path"]
    if sha256_file(ruta) != item["sha256"]:
        raise ValueError(f"Hash incorrecto: {ruta}")
    return read_image(ruta, item.get("crop")).astype(np.float32)


def pool_par(caso):
    items = [x for x in pool_items() if x["case_id"] == caso]
    original = cargar_pool_item(next(x for x in items if x["variant"] == "original"))
    corregida = cargar_pool_item(next(x for x in items if x["variant"] in ("corregida", "realzada")))
    fov = np.ones(original.shape, dtype=bool)
    if original.shape != corregida.shape:
        raise ValueError(f"Geometría desigual para {caso}: {original.shape} y {corregida.shape}")
    # Una escala común evita borrar diferencias de contraste debidas al TP1.
    lo, hi = np.percentile(original, (1, 99))
    return {n: np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
            for n, a in (("original_pool", original), ("corregida", corregida))}, fov


def _pred_seg(prob, meta, r):
    mask = po.postprocesar(prob, r["fov"], **meta["postproceso"])
    met = me.metricas_segmentacion(mask, r["gt"], r["fov"])
    return mask, met


def _confusion(res):
    fig, ejes = plt.subplots(1, len(res), figsize=(7.7, 3.3))
    for ax, (nombre, m) in zip(ejes, res.items()):
        a = np.array(m["matriz"])
        ax.imshow(a, cmap="Blues", vmin=0, vmax=3)
        for i, j in np.ndindex(a.shape):
            ax.text(j, i, str(a[i,j]), ha="center", va="center", color="white" if a[i,j] > 1 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=m["clases"], yticklabels=m["clases"],
               title=nombre, xlabel="Predicción", ylabel="Referencia")
    fig.tight_layout()
    fig.savefig(ACT7 / "confusion_test.png", dpi=160)
    plt.close(fig)


def clasificacion(ids, familia, dev):
    res = {}
    for n in (SVM, f"dl_clf_{familia}"):
        filas = []
        if n == SVM:
            m, meta = cl.cargar_final(n)
            X, _, _ = cl.matriz(meta["conjunto_features"])
            for clave in ids:
                x = X.loc[[clave], meta["features"]].to_numpy()
                t = perf_counter()
                pred, p = m.predict(x)[0], m.predict_proba(x)[0]
                t = perf_counter() - t
                filas.append(dict(imagen_id=clave, grupo=datos.grupo_de(clave), prediccion=pred,
                                  probabilidades=dict(zip(m.classes_, map(float,p))), tiempo_inferencia_s=t))
        else:
            m, meta = cnn.cargar(familia, dev)
            for clave in ids:
                r = pp.cargar_preprocesada(clave)
                t = perf_counter()
                p, _, _ = cnn.predecir(m, meta, r["img"], r["fov"])
                filas.append(dict(imagen_id=clave, grupo=datos.grupo_de(clave),
                                  prediccion=datos.CLASES[int(p.argmax())],
                                  probabilidades=dict(zip(datos.CLASES, map(float,p))),
                                  tiempo_inferencia_s=perf_counter()-t))
        met = me.metricas_clasificacion([f["grupo"] for f in filas], [f["prediccion"] for f in filas])
        cfg = _cfg_test(meta, n, tarea="clasificacion", clases=list(datos.CLASES),
                        n_por_clase_test=dict(Counter(f["grupo"] for f in filas)),
                        unidad_muestra="imagen", enfoque="ML clásico" if n == SVM else "Deep Learning",
                        tiempo_inferencia_s=float(np.mean([f["tiempo_inferencia_s"] for f in filas])))
        registro.registrar(registro.filas_clasificacion(cfg, met, filas))
        pd.DataFrame(filas).to_csv(ACT7 / f"{n}_predicciones.csv", index=False)
        res[n] = met
    escribir_json(ACT7 / "clasificacion_test.json", res)
    _confusion(res)


def _figuras_act7(eficiencia, principal):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for familia, d in eficiencia.groupby("familia"):
        g = d.groupby("n_train")["dice"]
        ax.errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", capsize=3, label=familia)
    ax.set(xlabel="Imágenes de entrenamiento", ylabel="Dice en test", xticks=sorted(eficiencia.n_train.unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(ACT7 / "eficiencia.png", dpi=160)
    plt.close(fig)
    cols = ["dice", "iou", "sensibilidad", "especificidad"]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    principal.groupby("modelo")[cols].mean().T.plot.bar(yerr=principal.groupby("modelo")[cols].std().T, ax=ax,
                                                       rot=0, capsize=3, ylim=(0,1.1))
    ax.set_ylabel("Media ± desvío por imagen")
    fig.tight_layout()
    fig.savefig(ACT7 / "segmentacion.png", dpi=160)
    plt.close(fig)


def _guardar_npz(ruta, **datos):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **datos)
    tmp.replace(ruta)


def _figura_activacion(familia, dev):
    clave = splits.leer_split()["segmentacion"]["val"][0]
    r = pp.cargar_preprocesada(clave)
    m, meta = cnn.cargar(familia, dev)
    p, img, mapas = cnn.predecir(m, meta, r["img"], r["fov"], mapas=True)
    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
    for fila, (capa, canales) in enumerate(mapas.items()):
        for col, ax in enumerate(axs[fila]):
            ax.imshow(img if col == 0 else canales[col-1], cmap="gray" if col == 0 else "magma")
            ax.set_title("Entrada" if col == 0 else f"{capa} {col-1}", fontsize=8)
            ax.axis("off")
    fig.suptitle(f"{familia} · {clave} (desarrollo)")
    fig.tight_layout()
    fig.savefig(ACT7 / f"activaciones_{familia}.png", dpi=150)
    plt.close(fig)


def _comparacion_img(clave, r, mapas, mejor):
    fig, ejes = plt.subplots(2, 3, figsize=(10, 6))
    colores = np.array([[0,0,0,0], [0.1,0.85,0.35,0.75], [0.95,0.25,0.15,0.85], [0.15,0.5,1.,0.9]])
    for fila, n in enumerate((RF, mejor)):
        prob, mask = mapas[n]
        for ax in ejes[fila]:
            ax.axis("off")
        ejes[fila, 0].imshow(r["rgb"])
        ejes[fila, 0].imshow(colores[me.mapa_tp_fp_fn(mask,r["gt"],r["fov"])])
        ejes[fila, 0].set_title(f"{n} · TP verde, FP rojo, FN azul", fontsize=8)
        ejes[fila, 1].imshow(prob, cmap="viridis", vmin=0, vmax=1)
        ejes[fila, 1].set_title("Probabilidad de vaso")
        ejes[fila, 2].imshow(me.entropia(prob)*r["fov"], cmap="inferno", vmin=0, vmax=1)
        ejes[fila, 2].set_title("Entropía binaria")
    fig.suptitle(clave)
    fig.tight_layout()
    fig.savefig(ACT7 / "figuras" / f"{clave}.png", dpi=155)
    plt.close(fig)


def segmentacion(ids, mejor, rf, dl):
    principal, curva = [], []
    (ACT7 / "figuras").mkdir(exist_ok=True)
    mayor = max(rf)
    for clave in ids:
        r = pp.cargar_preprocesada(clave)
        inicio = perf_counter()
        stack, _ = features.calcular_stack(r["img"], r["fov"])
        t_features = perf_counter() - inicio
        resultados = {}
        for n, (m, meta) in rf.items():
            prob, tiempos = sg.predecir_desde_stack(m, stack, r["fov"], columnas=meta.get("columnas"))
            resultados[RF if n == mayor else f"ml_seg_rf_n{n}"] = (prob, meta, t_features + tiempos)
        del stack
        for n, par in dl.items():
            t = perf_counter()
            p = prob_dl(par, r["img"], r["fov"])
            resultados[n] = (p, par[1], perf_counter()-t)
        mapas = {}
        for n, (p, m, t) in resultados.items():
            mask, met = _pred_seg(p, m, r)
            base = dict(modelo=n, imagen_id=clave, grupo=datos.grupo_de(clave), tiempo_inferencia_s=t, **met)
            if n == RF or n == REFERENCIA or "_n" in n:
                num = len(m.get("ids_train", m.get("ajustes", {}).get("ids_train", range(mayor))))
                curva.append(dict(base, familia="RF" if n.startswith("ml_") else "U-Net", n_train=num))
            if n in (RF, mejor):
                mapas[n] = (p, mask)
                e = me.entropia(p)
                principal.append(dict(base, **zonas(mask,r["gt"],r["fov"]),
                    **_zona_metricas(mask,p,r,clave),
                    **descriptores.comparar_estructura(mask,r["gt"],r["fov"]),
                    entropia_error=float(e[r["fov"] & (mask != r["gt"])].mean()),
                    entropia_acierto=float(e[r["fov"] & (mask == r["gt"])].mean())))
                _guardar_npz(ACT7 / "mapas" / f"{clave}_{n}.npz", prob=p.astype(np.float16), mask=mask)
            if n in (RF, REFERENCIA, DEGRADADA, mejor):
                _guardar_npz(ACT8 / "originales" / f"{clave}_{n}.npz",
                             metricas=np.array(json.dumps(met)), tiempo=np.array(t))
        if clave in (ids[0], ids[len(ids)//2], ids[-1]):
            _comparacion_img(clave, r, mapas, mejor)
        print(f"Act. 7 · {clave}", flush=True)
    p, c = pd.DataFrame(principal), pd.DataFrame(curva)
    p.to_csv(ACT7 / "segmentacion_por_imagen.csv", index=False)
    c.to_csv(ACT7 / "eficiencia_por_imagen.csv", index=False)
    cols = ["dice", "iou", "sensibilidad", "especificidad"]
    p.groupby(["modelo","grupo"])[cols].agg(["mean","std"]).to_csv(ACT7 / "segmentacion_por_grupo.csv")
    _figuras_act7(c, p)
    metas = {RF: rf[mayor][1], **{f"ml_seg_rf_n{k}": m for k, (_,m) in rf.items() if k != mayor},
             **{n: par[1] for n,par in dl.items()}}
    for conjunto, d in (("principal", p), ("eficiencia", c)):
        for n, g in d.groupby("modelo"):
            m = metas[n]
            cfg = _cfg_test(m, n, tarea="segmentacion", clases=["fondo","vaso"],
                enfoque="ML clásico" if n.startswith("ml_") else "Deep Learning",
                unidad_muestra="pixel" if n.startswith("ml_") else "parche", umbral=m["postproceso"]["umbral"], postproceso=m["postproceso"],
                tiempo_inferencia_s=g.tiempo_inferencia_s.mean(),
                hiperparametros={**m.get("registro",m).get("hiperparametros",{}), "evaluacion_act7": conjunto})
            registro.registrar(registro.filas_segmentacion(cfg, g.to_dict("records")))


def _zona_metricas(mask, prob, r, clave):
    f, g = r["fov"], r["gt"]
    distancia = ndi.distance_transform_edt(f)
    borde_fov = f & (distancia <= 15)
    disco = np.zeros(f.shape, dtype=bool)
    from tp3 import rois

    y0, x0, radio, _, _ = rois.geometria(clave)
    y, x = np.ogrid[:f.shape[0], :f.shape[1]]
    disco = ((y - y0)**2 + (x - x0)**2 <= radio**2) & f
    ent = me.entropia(prob)
    filas = {}
    for nombre, zona in (("borde_FOV_15px", borde_fov), ("disco", disco), ("resto", f & ~disco & ~borde_fov)):
        if zona.any():
            filas[f"{nombre}_entropia"] = float(ent[zona].mean())
            filas[f"{nombre}_fraccion_error"] = float((mask[zona] != g[zona]).mean())
    return filas


def _rob_figura(tabla):
    nombres = {REFERENCIA: "U-Net base", DEGRADADA: "U-Net con degradaciones", RF: "RF"}
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, variable, titulo in zip(ejes, ("delta_degradada", "delta_correccion"),
                                  ("Degradada menos original", "Corregida menos degradada")):
        pivot = tabla.pivot(index="degradacion", columns="modelo", values=variable).rename(columns=nombres)
        pivot.plot.bar(ax=ax, legend=False, rot=23)
        ax.axhline(0, color="0.35", lw=1)
        ax.set(xlabel="", ylabel="Cambio medio de Dice", title=titulo)
    ejes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ACT8 / "robustez.png", dpi=170)
    plt.close(fig)


def _firmar(archivos, datos):
    h = hashlib.sha256(json.dumps(datos, sort_keys=True).encode())
    for ruta in archivos:
        h.update(sha256_file(ruta).encode())
    return h.hexdigest()[:16]


def robustez(ids, rf, dl, mejor):
    variantes = dict.fromkeys((REFERENCIA, DEGRADADA, mejor))
    modelos = {RF: rf, **{n: dl[n] for n in variantes}}
    archivos = [rutas.MODELOS / f"{RF}.joblib"]
    archivos += [rutas.MODELOS / f"{n}.pt" for n in variantes]
    firma = _firmar(archivos, dict(split=splits.leer_split()["hash"], degradaciones=dg.PARAMETROS,
                                  correcciones=dg.CORRECCIONES, version=1,
                                  preproceso=pp.leer_config(),
                                  postproceso={n: par[1]["postproceso"] for n, par in modelos.items()}))
    parciales = rutas.PROCESADO / "act8" / firma
    filas = []
    for clave in ids:
        r = pp.cargar_preprocesada(clave)
        originales = {}
        for n in modelos:
            with np.load(ACT8 / "originales" / f"{clave}_{n}.npz") as z:
                originales[n] = (json.loads(str(z["metricas"])), float(z["tiempo"]))
        for k, (tipo, params) in enumerate(dg.PARAMETROS.items()):
            parcial = parciales / f"{clave}_{tipo}.json"
            if parcial.is_file():
                filas.extend(leer_json(parcial))
                continue
            muestra = []
            rng = np.random.default_rng([splits.leer_split()["semilla"], ids.index(clave), k])
            degradada = dg.degradar(r["img"], tipo, rng)
            degradada = pp.rellenar_fuera_fov(degradada, r["fov"])
            corregida = dg.corregir(degradada, tipo, r["fov"])
            for n, par in modelos.items():
                limpio, tl = originales[n]
                base = dict(imagen_id=clave, grupo=datos.grupo_de(clave),
                            degradacion=tipo, modelo=n, dice_original=limpio["dice"])
                muestra.append(dict(base, version="original", tiempo_inferencia_s=tl, **limpio))
                for version, x in (("degradada", degradada), ("corregida", corregida)):
                    t = perf_counter()
                    if n == RF:
                        p, _ = sg.predecir_mapa(par[0], x, r["fov"], columnas=par[1].get("columnas"))
                    else:
                        p = prob_dl(par, x, r["fov"])
                    segundos = perf_counter() - t
                    _, met = _pred_seg(p, par[1], r)
                    muestra.append(dict(base, version=version, tiempo_inferencia_s=segundos, **met))
            escribir_json(parcial, muestra)
            filas.extend(muestra)
            print(f"Act. 8 · {clave} · {tipo}", flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(ACT8 / "hrf_por_imagen.csv", index=False)
    cols = ["dice", "iou", "sensibilidad", "especificidad"]
    d.groupby(["modelo","degradacion","version"])[cols].agg(["mean","std"]).to_csv(ACT8 / "metricas_por_condicion.csv")
    gr = d.pivot(index=["modelo","degradacion","imagen_id"], columns="version", values="dice")
    gr["delta_degradada"] = gr["degradada"] - gr["original"]
    gr["delta_correccion"] = gr["corregida"] - gr["degradada"]
    gr["delta_corregida"] = gr["corregida"] - gr["original"]
    gr.to_csv(ACT8 / "cambios_pareados.csv")
    tabla = gr.groupby(["modelo","degradacion"]).mean().reset_index()
    tabla.to_csv(ACT8 / "tabla_robustez.csv", index=False)
    _rob_figura(tabla)
    for (n, tipo, version), g in d.groupby(["modelo","degradacion","version"]):
        m = modelos[n][1]
        cfg = _cfg_test(m, n, tarea="segmentacion", clases=["fondo","vaso"], version=version,
                        degradacion={"tipo":tipo, **dg.PARAMETROS[tipo],
                            "correccion":dg.CORRECCIONES[tipo] if version == "corregida" else None},
                        umbral=m["postproceso"]["umbral"], postproceso=m["postproceso"],
                        tiempo_inferencia_s=g.tiempo_inferencia_s.mean(),
                        observaciones="Act. 8. Misma instancia de degradación en todos los modelos.")
        registro.registrar(registro.filas_segmentacion(cfg, g.to_dict("records")))


def ejecutar(dev, solo_preparar=False):
    ACT7.mkdir(parents=True, exist_ok=True)
    ACT8.mkdir(parents=True, exist_ok=True)
    if solo_preparar:
        preparar_rf()
        return
    s = splits.leer_split()
    seg = leer_json(rutas.RESULTADOS / "act5/seleccion.json")
    clf = leer_json(rutas.RESULTADOS / "act6/seleccion.json")
    if seg["hash_split"] != s["hash"] or clf["hash_split"] != s["hash"]:
        raise ValueError("Los modelos y el split instalado no coinciden.")
    rf = preparar_rf()
    mejor, familia = seg["mejor"], clf["mejor"]
    menores = [f"dl_seg_n{k}" for k in s["eficiencia_datos"] if k != "todas"]
    dl = {n: unet.cargar(n, dev) for n in dict.fromkeys([mejor, REFERENCIA, DEGRADADA, *menores])}
    cnn.cargar(familia, dev)  # Verifica los pesos antes de abrir test.
    with open(REGISTRO_DL, encoding="utf-8-sig", newline="") as f:
        registro.registrar(list(csv.DictReader(f)))
    protocolo = dict(hash_split=s["hash"], test=s["test"], version=1, dispositivo=str(dev),
                     segmentacion=[RF, mejor], clasificacion=[SVM, familia],
                     preproceso=pp.leer_config(),
                     postproceso={**{n: par[1]["postproceso"] for n, par in dl.items()},
                         **{par[1]["registro"]["modelo"] if "registro" in par[1] else RF:
                            par[1]["postproceso"] for par in rf.values()}})
    archivos = [rutas.MODELOS / f"{n}.pt" for n in [*dl, *(f"dl_clf_{x}" for x in cnn.FAMILIAS)]]
    archivos.extend(rutas.MODELOS / f"{n}.joblib" for n in [RF, SVM, *(f"ml_seg_rf_n{k}" for k in rf if k != max(rf))])
    protocolo["firma"] = _firmar(archivos, protocolo)
    marca = ACT7 / "protocolo.json"
    salidas = [ACT7 / "clasificacion_test.json", ACT7 / "segmentacion_por_imagen.csv"]
    salidas += [ACT8 / "originales" / f"{i}_{n}.npz"
                for i in s["test"] for n in dict.fromkeys((RF, REFERENCIA, DEGRADADA, mejor))]
    # Act. 7 y 8 son la misma fase final. Reintentar una interrupción conserva
    # la comparación y sólo repite una etapa terminada si cambió su entrada.
    if marca.is_file() and leer_json(marca) == protocolo and all(p.is_file() for p in salidas):
        print("Act. 7 ya calculada con los mismos pesos; retomando Act. 8.", flush=True)
    else:
        segmentacion(s["test"], mejor, rf, dl)
        clasificacion(s["test"], familia, dev)
        for n in cnn.FAMILIAS:
            _figura_activacion(n, dev)
        escribir_json(marca, protocolo)
    robustez(s["test"], rf[max(rf)], dl, mejor)
    evaluar_pool(rf[max(rf)], {n: dl[n] for n in dict.fromkeys((mejor, REFERENCIA, DEGRADADA))})
    print("Evaluación lista.", flush=True)


def evaluar_pool(rf, dl):
    """Persiste predicciones cualitativas para versiones reales del TP1."""
    (ACT8 / "pool").mkdir(exist_ok=True)
    modelos = {RF: rf, **dl}
    casos = sorted({x["case_id"] for x in pool_items()})
    filas, registro_pool = [], {n: [] for n in modelos}
    for caso in casos:
        imagenes, fov = pool_par(caso)
        fig, ejes = plt.subplots(len(modelos) + 1, 2, figsize=(6.8, 2.6*(len(modelos)+1)))
        for col, (version, img) in enumerate(imagenes.items()):
            ejes[0,col].imshow(img, cmap="gray", vmin=0, vmax=1)
            etiqueta = "realzada" if caso == "Retina1_2" and version == "corregida" else version
            ejes[0,col].set_title(etiqueta)
            arrays = {"img": img}
            for k, (n, par) in enumerate(modelos.items(), 1):
                t = perf_counter()
                if n == RF:
                    p, _ = sg.predecir_mapa(par[0], img, fov, columnas=par[1].get("columnas"))
                else:
                    p = prob_dl(par, img, fov)
                t = perf_counter() - t
                mask = po.postprocesar(p, fov, **par[1]["postproceso"])
                arrays[f"{n}_prob"] = p.astype(np.float16)
                arrays[f"{n}_mask"] = mask
                ejes[k,col].imshow(img, cmap="gray", vmin=0, vmax=1)
                ejes[k,col].imshow(np.ma.masked_where(~mask, mask), cmap="autumn", alpha=0.55)
                ejes[k,col].set_title(n, fontsize=8)
                fila = dict(imagen_id=caso, modelo=n, version=etiqueta,
                            fraccion_segmentada=float(mask.mean()), tiempo_inferencia_s=t)
                filas.append(fila)
                registro_pool[n].append(fila)
            _guardar_npz(ACT8 / "pool" / f"{caso}_{version}.npz", **arrays)
        for ax in ejes.flat:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(ACT8 / "pool" / f"{caso}.png", dpi=145)
        plt.close(fig)
    pd.DataFrame(filas).to_csv(ACT8 / "pool" / "predicciones.csv", index=False)
    for n, items in registro_pool.items():
        for v in sorted({f["version"] for f in items}):
            meta = modelos[n][1]
            cfg = _cfg_test(meta, n, tarea="segmentacion", clases=["fondo","vaso"],
                            base_datos="Pool TP1", version=v,
                            umbral=meta["postproceso"]["umbral"], postproceso=meta["postproceso"],
                            observaciones="Evaluación cualitativa. Sin referencia manual.")
            cfg["conjunto_evaluado"] = "externo"
            cfg["experimento_id"] = registro.experimento_id(cfg)
            registro.registrar([dict(cfg, imagen_id=f["imagen_id"], grupo="",
                                     tiempo_inferencia_s=f["tiempo_inferencia_s"],
                                     metricas_extra={"fraccion_segmentada": f["fraccion_segmentada"]})
                                for f in items if f["version"] == v])
