"""Secciones de ML clásico para segmentación (Act. 3).

    SeccionFeatureMaps   Descriptores › Feature maps por píxel
    SeccionEntrenarML    Segmentar › Entrenar y comparar: k-NN, SVM o RF con la máscara completa,
                         evaluados en validación y registrados en el CSV
    SeccionSegmentarML   Segmentar › ML clásico: aplica un modelo guardado a una imagen y
                         guarda la máscara final y su TP/FP/FN
    SeccionTrazos        Segmentar › Entrenamiento con trazos: pintar vaso/fondo en napari y
                         entrenar k-NN, SVM y RF con esos píxeles, comparados con la máscara completa
"""

import json
import time
import traceback

import numpy as np

from tp3 import datos, metricas as me, postproceso as po, preproceso as pp, rutas, splits


def _ids():
    import pandas as pd

    return pd.read_csv(rutas.MANIFEST).imagen_id.tolist() if rutas.MANIFEST.exists() else []


def _combo_imagenes(solo=None):
    from qtpy.QtWidgets import QComboBox

    c = QComboBox()
    try:
        s = splits.leer_split()
    except Exception:  # noqa: BLE001
        s = None
    for i in _ids():
        conjunto = splits.conjunto_de(i, s) if s else "-"
        if solo is None or conjunto in solo:
            c.addItem(f"{i} · {datos.grupo_de(i)} · {conjunto}", i)
    return c


def _boton(texto, accion, lay):
    from qtpy.QtWidgets import QPushButton

    b = QPushButton(texto)
    b.clicked.connect(accion)
    lay.addWidget(b)
    return b


def _asegurar_imagen(viewer, i, r):
    nombre = f"{i} · canal verde"
    if nombre not in viewer.layers:
        viewer.add_image(r["img"], name=nombre, colormap="gray", contrast_limits=(0, 1))
    return nombre


# ------------------------------------------------------------------ feature maps

class SeccionFeatureMaps:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QCheckBox, QFormLayout, QGridLayout, QVBoxLayout, QWidget

        from tp3.ml import features

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        form = QFormLayout()
        lay.addLayout(form)
        self.imagen = _combo_imagenes()
        form.addRow("Imagen", self.imagen)
        familias = list(dict.fromkeys(features.familia(n) for n in features.nombres_features()))
        grilla = QGridLayout()
        self.familias = {}
        for k, f in enumerate(familias):
            cb = QCheckBox(f)
            cb.setChecked(f in ("intensidad", "gabor", "frangi"))
            grilla.addWidget(cb, k // 4, k % 4)
            self.familias[f] = cb
        lay.addLayout(grilla)
        _boton("Calcular feature maps y agregarlos como capas", self.calcular, lay)

    def calcular(self):
        from tp3.ml import features

        try:
            i = self.imagen.currentData()
            r = pp.cargar_preprocesada(i)
            t = time.time()
            stack, nombres = features.calcular_stack(r["img"], r["fov"])
            _asegurar_imagen(self.viewer, i, r)
            elegidas = [k for k, n in enumerate(nombres) if self.familias[features.familia(n)].isChecked()]
            for k in elegidas:
                m = np.where(r["fov"], stack[..., k], np.nan)
                lo, hi = np.nanpercentile(m, [1, 99])
                self.viewer.add_image(m, name=f"{i} · f · {nombres[k]}", colormap="viridis",
                                      contrast_limits=(float(lo), float(hi) if hi > lo else float(lo) + 1e-6),
                                      visible=False)
            self.informar(
                f"FEATURE MAPS · {i}\n{len(nombres)} mapas calculados en {time.time() - t:.1f} s; "
                f"{len(elegidas)} agregados como capas (ocultas; activarlas en la lista de capas).\n\n"
                "Familias: " + ", ".join(f for f, cb in self.familias.items() if cb.isChecked()) +
                "\nDetalle de escalas y justificación: src/tp3/ml/features.py")
        except Exception as e:  # noqa: BLE001
            self.informar(f"FEATURE MAPS · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")


# ------------------------------------------------------------------ utilidades de modelos

def hiper_por_defecto(familia):
    """Mejores hiperparámetros de la grilla (resultados/act3/mejores_modelos.csv) o un valor razonable."""
    import pandas as pd

    ruta = rutas.RESULTADOS / "act3" / "mejores_modelos.csv"
    if ruta.exists():
        m = pd.read_csv(ruta).set_index("familia")
        if familia in m.index:
            return json.loads(m.loc[familia, "hiperparametros"])
    return {"knn": dict(n_neighbors=61, weights="distance"), "svm": dict(kernel="linear", C=10),
            "rf": dict(n_estimators=300, max_depth=None, min_samples_leaf=5)}[familia]


def _ajustar_hiper(familia, hiper, n_muestras):
    """k-NN no puede usar más vecinos que la mitad de las muestras (p. ej. con pocos trazos)."""
    if familia == "knn" and hiper.get("n_neighbors", 5) > max(1, n_muestras // 2):
        return {**hiper, "n_neighbors": max(1, n_muestras // 2)}
    return hiper


def evaluar_en_validacion(modelo, familia, hiper, Xt, yt, origen, guardar_como=None, columnas_extra=None):
    """Entrena con (Xt, yt), evalúa en la muestra natural de validación, registra en el CSV.

    Devuelve dict con familia, hiperparámetros efectivos, métricas medias, tiempos y experimento_id.
    """
    from tp3 import registro
    from tp3.ml import evaluacion as ev, muestreo, segmentacion as sg

    s = splits.leer_split()
    Xv, yv, gv, nombres = muestreo.cargar_muestras(s["segmentacion"]["val"], "nat")
    t = time.time()
    modelo.fit(Xt, yt)
    t_fit = time.time() - t
    t = time.time()
    umbral, por_imagen = ev.evaluar(sg.puntaje(modelo, Xv), yv, gv)
    t_pred = time.time() - t
    res = ev.resumen(por_imagen)
    cfg = registro.config(
        tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel", conjunto_evaluado=ev.CONJUNTO,
        clases=["fondo", "vaso"], n_por_clase_train=dict(fondo=int((yt == 0).sum()), vaso=int((yt == 1).sum())),
        features=nombres, n_features=len(nombres), escalado=sg.escalado(familia), seleccion_features="ninguna",
        modelo=sg.NOMBRES[familia], hiperparametros=hiper, umbral=umbral,
        tiempo_entrenamiento_s=round(t_fit, 2), observaciones=origen,
        **{"tratamiento_desbalance": "muestreo balanceado 1:1", **(columnas_extra or {})})
    registro.registrar(registro.filas_segmentacion(cfg, por_imagen))
    if guardar_como:
        sg.guardar(modelo, guardar_como, dict(
            familia=familia, modelo=f"{sg.NOMBRES[familia]} ({origen.split(':')[0].lower()})",
            hiperparametros=hiper, features=nombres, columnas=None,
            # Umbral elegido en la muestra; limpieza validada en la Act. 3 para imágenes completas.
            postproceso=po.parametros(umbral, 0, 1, 100), entrenamiento=origen, hash_split=s["hash"],
            metricas_val=dict(dice=res["dice"], dice_desvio=res["dice_desvio"], sensibilidad=res["sensibilidad"],
                              especificidad=res["especificidad"]), experimento_id=cfg["experimento_id"]))
    return dict(familia=familia, hiper=hiper, umbral=umbral, t_fit=t_fit, t_pred=t_pred,
                experimento_id=cfg["experimento_id"], n_train=len(yt), **res)


def _tabla(filas, titulo):
    from tp3.ml import segmentacion as sg

    lineas = [titulo, "", f"{'modelo':15s} {'Dice':>13s} {'AUC-PR':>7s} {'Se':>6s} {'Sp':>6s} {'entrena':>8s} "
                          f"{'predice':>8s}  hiperparámetros"]
    for f in filas:
        lineas.append(f"{sg.NOMBRES[f['familia']]:15s} {f['dice']:.3f} ± {f['dice_desvio']:.3f} {f['auc_pr']:7.3f} "
                      f"{f['sensibilidad']:6.3f} {f['especificidad']:6.3f} {f['t_fit']:7.1f}s {f['t_pred']:7.1f}s  "
                      f"{json.dumps(f['hiper'])}")
    return "\n".join(lineas)


# ------------------------------------------------------------------ entrenar y comparar

class SeccionEntrenarML:
    """Entrena k-NN, SVM o RF con la máscara completa de las 28 imágenes de train y lo evalúa en validación."""

    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

        from tp3.ml import segmentacion as sg

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        ayuda = QLabel("Entrena con la muestra balanceada de las 28 imágenes de entrenamiento (máscara completa) y "
                       "evalúa en la muestra natural de las 8 de validación. Cada corrida queda en el CSV de "
                       "experimentos. Los hiperparámetros por defecto son los mejores de la grilla.")
        ayuda.setWordWrap(True)
        lay.addWidget(ayuda)
        form = QFormLayout()
        lay.addLayout(form)
        self.familia = QComboBox()
        for f in ("rf", "knn", "svm"):
            self.familia.addItem(sg.NOMBRES[f], f)
        self.hiper = QPlainTextEdit()
        self.hiper.setMaximumHeight(70)
        form.addRow("Modelo", self.familia)
        form.addRow("Hiperparámetros (JSON)", self.hiper)
        self.guardar = QCheckBox("Guardar como modelo (para aplicarlo en 'ML clásico')")
        lay.addWidget(self.guardar)
        _boton("Entrenar y evaluar en validación", self.entrenar, lay)
        _boton("Comparar k-NN, SVM y Random Forest (mejores hiperparámetros)", self.comparar, lay)
        self.familia.currentIndexChanged.connect(self._defecto)
        self._defecto()

    def _defecto(self):
        self.hiper.setPlainText(json.dumps(hiper_por_defecto(self.familia.currentData())))

    def _entrenar_uno(self, familia, hiper, guardar):
        from tp3.ml import muestreo, segmentacion as sg

        s = splits.leer_split()
        Xt, yt, _, _ = muestreo.cargar_muestras(s["segmentacion"]["train"], "bal",
                                                n_max_por_imagen=sg.N_POR_IMAGEN[familia], semilla=1)
        return evaluar_en_validacion(
            sg.construir(familia, **hiper), familia, hiper, Xt, yt,
            origen="Entrenado desde el widget: máscara completa de las 28 imágenes de train",
            guardar_como=f"ml_seg_widget_{familia}" if guardar else None)

    def _procesar(self):
        from qtpy.QtWidgets import QApplication

        QApplication.processEvents()

    def entrenar(self):
        try:
            fam = self.familia.currentData()
            hiper = json.loads(self.hiper.toPlainText() or "{}")
            self.informar(f"ENTRENAR · {fam} {hiper} ... (k-NN segundos; RF y SVM menos de 1 min)")
            self._procesar()
            r = self._entrenar_uno(fam, hiper, self.guardar.isChecked())
            self.informar(_tabla([r], "ENTRENAR · validación (muestra natural de 8 imágenes)") +
                          ("\n\nGuardado como modelo: aparece en 'ML clásico' tras 'Actualizar lista de modelos'."
                           if self.guardar.isChecked() else "") + "\nRegistrado en resultados/resultados_tp3.csv.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"ENTRENAR · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def comparar(self):
        try:
            self.informar("COMPARAR · entrenando k-NN, SVM y Random Forest ... (~2 min)")
            self._procesar()
            filas = [self._entrenar_uno(f, hiper_por_defecto(f), False) for f in ("knn", "svm", "rf")]
            self.informar(_tabla(filas, "COMPARAR · máscara completa (28 imágenes) · validación, muestra natural") +
                          "\n\nLas cifras con las 8 imágenes completas (umbral y limpieza elegidos en validación) están "
                          "en resultados/act3/mejores_modelos.csv.\nRegistrado en resultados/resultados_tp3.csv.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"COMPARAR · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")


# ------------------------------------------------------------------ aplicar un modelo

def aplicar_modelo(viewer, nombre_modelo, i, informar):
    """Aplica un modelo guardado a la imagen i; agrega probabilidad, máscara, entropía y TP/FP/FN.

    Devuelve un dict con los resultados para poder guardarlos.
    """
    from tp3.ml import segmentacion as sg

    modelo, meta = sg.cargar(nombre_modelo)
    r = pp.cargar_preprocesada(i)
    t = time.time()
    prob, t_inf = sg.predecir_mapa(modelo, r["img"], r["fov"])
    pp_ = meta["postproceso"]
    mask = po.postprocesar(prob, r["fov"], **pp_)
    tpfpfn = me.mapa_tp_fp_fn(mask, r["gt"], r["fov"])
    _asegurar_imagen(viewer, i, r)
    etiqueta = meta.get("modelo", nombre_modelo)
    viewer.add_image(prob, name=f"{i} · {etiqueta} · probabilidad", colormap="magma", contrast_limits=(0, 1),
                     opacity=0.7)
    viewer.add_image(np.where(r["fov"], me.entropia(prob), 0).astype(np.float32),
                     name=f"{i} · {etiqueta} · entropía", colormap="inferno", contrast_limits=(0, 1), visible=False)
    viewer.add_labels(mask.astype(np.uint8), name=f"{i} · {etiqueta} · máscara", opacity=0.6)
    viewer.add_labels(tpfpfn, name=f"{i} · {etiqueta} · TP/FP/FN", colormap=me.colores_tp_fp_fn(), opacity=0.8,
                      visible=False)
    m = me.metricas_segmentacion(mask, r["gt"], r["fov"])
    conjunto = splits.conjunto_de(i)
    aviso = ("\n\nATENCIÓN: imagen de TEST. Mirarla no debe influir en ninguna decisión del modelo; "
             "el test se evalúa una sola vez al final." if conjunto == "test" else
             "\n\nImagen de ENTRENAMIENTO: el modelo la vio, las métricas son optimistas." if conjunto == "train" else "")
    informar(
        f"SEGMENTACIÓN ML · {etiqueta} · {i} ({datos.grupo_de(i)}, {conjunto})\n"
        f"Umbral {pp_['umbral']:.3f} · apertura {pp_['apertura']} · cierre {pp_['cierre']} · "
        f"objeto mínimo {pp_['min_objeto']} px (elegidos en validación)\n"
        f"Dice {m['dice']:.3f}   IoU {m['iou']:.3f}   Se {m['sensibilidad']:.3f}   Sp {m['especificidad']:.3f}   "
        f"accuracy {m['accuracy']:.3f}\n"
        f"Tiempo: {time.time() - t:.1f} s ({t_inf:.1f} s de clasificación, el resto features)\n"
        "Capas: probabilidad, máscara, entropía y TP/FP/FN (verde TP, naranja FP, azul FN)." + aviso)
    return dict(imagen=i, nombre_modelo=nombre_modelo, etiqueta=etiqueta, img=r["img"], fov=r["fov"], prob=prob,
                mascara=mask, tpfpfn=tpfpfn, metricas=m, postproceso=pp_)


def guardar_resultado(res, carpeta=None):
    """Guarda en resultados/act3/mascaras/ la máscara final, el TP/FP/FN, su superposición y la probabilidad."""
    from PIL import Image

    carpeta = carpeta or rutas.RESULTADOS / "act3" / "mascaras"
    carpeta.mkdir(parents=True, exist_ok=True)
    base = carpeta / f"{res['imagen']}__{res['nombre_modelo']}"
    Image.fromarray(res["mascara"].astype(np.uint8) * 255).save(f"{base}_mascara.png")
    Image.fromarray(res["tpfpfn"]).save(f"{base}_tp_fp_fn_labels.png")       # 0 resto, 1 TP, 2 FP, 3 FN
    Image.fromarray(np.round(res["prob"] * 255).astype(np.uint8)).save(f"{base}_probabilidad.png")
    gris = np.round(np.clip(res["img"], 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([gris] * 3, -1)
    for k, (_, color) in me.ETIQUETAS_TP_FP_FN.items():
        rgb[res["tpfpfn"] == k] = [int(color[j:j + 2], 16) for j in (1, 3, 5)]
    Image.fromarray(rgb).save(f"{base}_tp_fp_fn.png")
    (carpeta / f"{base.name}.json").write_text(json.dumps(dict(
        imagen=res["imagen"], modelo=res["etiqueta"], archivo_modelo=res["nombre_modelo"],
        postproceso=res["postproceso"], metricas={k: v for k, v in res["metricas"].items()},
        colores_tp_fp_fn={n: c for _, (n, c) in me.ETIQUETAS_TP_FP_FN.items()}), indent=1, ensure_ascii=False,
        default=float), encoding="utf-8")
    return base


class SeccionSegmentarML:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QComboBox, QFormLayout, QVBoxLayout, QWidget

        self.viewer, self.informar = viewer, informar
        self.ultimo = None
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        form = QFormLayout()
        lay.addLayout(form)
        self.modelo = QComboBox()
        form.addRow("Modelo", self.modelo)
        self.imagen = _combo_imagenes()
        form.addRow("Imagen", self.imagen)
        _boton("Actualizar lista de modelos", self.refrescar, lay)
        _boton("Segmentar (probabilidad, máscara, entropía, TP/FP/FN)", self.segmentar, lay)
        _boton("Guardar la última máscara final y su TP/FP/FN en resultados/act3/mascaras/", self.guardar, lay)
        self.refrescar()

    def refrescar(self):
        from tp3.ml import segmentacion as sg

        self.modelo.clear()
        for n in sg.modelos_disponibles():
            meta = json.loads((rutas.MODELOS / f"{n}.json").read_text(encoding="utf-8"))
            dice = meta.get("metricas_val", {}).get("dice")
            self.modelo.addItem(f"{meta.get('modelo', n)} · {meta.get('entrenamiento', '')}"
                                + (f" · Dice val {dice:.3f}" if dice is not None else ""), n)
        k = self.modelo.findData("ml_seg_rf")  # el mejor de la Act. 3 y el más rápido
        if k >= 0:
            self.modelo.setCurrentIndex(k)

    def segmentar(self):
        try:
            n = self.modelo.currentData()
            if n is None:
                raise ValueError("No hay modelos entrenados: correr `pixi run act3-modelos`.")
            self.ultimo = aplicar_modelo(self.viewer, n, self.imagen.currentData(), self.informar)
        except Exception as e:  # noqa: BLE001
            self.informar(f"SEGMENTACIÓN ML · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def guardar(self):
        try:
            if self.ultimo is None:
                raise ValueError("Primero segmentar una imagen.")
            base = guardar_resultado(self.ultimo)
            try:
                base = base.relative_to(rutas.RAIZ)
            except ValueError:  # carpeta fuera del proyecto: se muestra la ruta completa
                pass
            self.informar(f"GUARDADO · {self.ultimo['imagen']} · {self.ultimo['etiqueta']}\n"
                          f"{base}_mascara.png (Labels final, 0/255)\n"
                          f"{base}_tp_fp_fn.png (superposición: verde TP, naranja FP, azul FN)\n"
                          f"{base}_tp_fp_fn_labels.png (valores 1 TP, 2 FP, 3 FN)\n"
                          f"{base}_probabilidad.png y .json con métricas y parámetros")
        except Exception as e:  # noqa: BLE001
            self.informar(f"GUARDAR · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")


# ------------------------------------------------------------------ trazos

PREFIJO_TRAZOS = "trazos · "


class SeccionTrazos:
    """Pintar vaso (1) y fondo (2) en 2-3 imágenes de entrenamiento y entrenar k-NN, SVM y RF con eso."""

    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QCheckBox, QFormLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

        from tp3.ml import segmentacion as sg

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        ayuda = QLabel("1) Elegir una imagen de entrenamiento y crear su capa de trazos.\n"
                       "2) Etiqueta 1 = vaso: pincel de 1-2 px, acercando la imagen, sobre la LÍNEA CENTRAL de "
                       "vasos gruesos y finos (el pincel no debe salirse del vaso). Etiqueta 2 = fondo: pincel "
                       "más grande, sobre fondo variado (pegado a los vasos, disco, periferia, mácula).\n"
                       "3) Repetir en 2 o 3 imágenes (una por grupo) y entrenar. Los trazos se guardan en "
                       "resultados/act3/trazos/ y se retoman al volver a crear la capa.")
        ayuda.setWordWrap(True)
        lay.addWidget(ayuda)
        form = QFormLayout()
        lay.addLayout(form)
        self.imagen = _combo_imagenes(solo=("train",))
        form.addRow("Imagen (train)", self.imagen)
        _boton("Crear capa de trazos para esta imagen", self.crear_capa, lay)
        _boton("Borrar sólo los trazos de vaso (etiqueta 1) de esta imagen", self.borrar_vaso, lay)
        fila = QHBoxLayout()
        self.familias = {}
        for f in ("knn", "svm", "rf"):
            cb = QCheckBox(sg.NOMBRES[f])
            cb.setChecked(True)
            fila.addWidget(cb)
            self.familias[f] = cb
        lay.addLayout(fila)
        _boton("Entrenar con todos los trazos y comparar con la máscara completa", self.entrenar, lay)

    def crear_capa(self):
        try:
            i = self.imagen.currentData()
            r = pp.cargar_preprocesada(i)
            _asegurar_imagen(self.viewer, i, r)
            nombre = PREFIJO_TRAZOS + i
            ruta = rutas.RESULTADOS / "act3" / "trazos" / f"{i}.png"
            if nombre in self.viewer.layers:
                capa = self.viewer.layers[nombre]
            else:
                previos = np.zeros(r["gt"].shape, np.uint8)
                if ruta.exists():  # retomar trazos guardados
                    from PIL import Image

                    previos = np.asarray(Image.open(ruta)).astype(np.uint8)
                capa = self.viewer.add_labels(previos, name=nombre, opacity=0.9)
            capa.mode = "paint"
            capa.brush_size = 2
            capa.selected_label = 1
            self.viewer.layers.selection.active = capa
            self.informar(f"TRAZOS · {i}\nCapa '{nombre}' lista en modo pincel (tamaño 2).\n"
                          "Etiqueta 1 = vaso: pincel 1-2 px sobre la línea central del vaso, sin salirse.\n"
                          "Etiqueta 2 = fondo: se puede subir el pincel (brush size) a 5-10.\n"
                          "Cambiar etiqueta con 'label' y tamaño con 'brush size' en el panel de la capa.\n"
                          "Acercar: rueda del mouse. Moverse sin pintar: mantener la barra espaciadora.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"TRAZOS · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def borrar_vaso(self):
        try:
            i = self.imagen.currentData()
            nombre = PREFIJO_TRAZOS + i
            if nombre not in self.viewer.layers:
                raise ValueError(f"Primero crear la capa de trazos de {i}.")
            capa = self.viewer.layers[nombre]
            datos_capa = np.asarray(capa.data).copy()
            n = int((datos_capa == 1).sum())
            datos_capa[datos_capa == 1] = 0
            capa.data = datos_capa
            self.informar(f"TRAZOS · {i}\nSe borraron {n} píxeles de vaso; los trazos de fondo se conservan.\n"
                          "Volver a pintar los vasos con etiqueta 1 y pincel de 1-2 px.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"TRAZOS · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def entrenar(self):
        try:
            familias = [f for f, cb in self.familias.items() if cb.isChecked()]
            if not familias:
                raise ValueError("Elegir al menos un modelo.")
            from qtpy.QtWidgets import QApplication

            def progreso(m):
                self.informar(f"TRAZOS · {m} ...\n(la ventana puede no responder mientras calcula; ~2-3 min en total)")
                QApplication.processEvents()

            progreso("guardando trazos")
            self.informar(entrenar_con_trazos(self.viewer, familias, progreso=progreso))
        except Exception as e:  # noqa: BLE001
            self.informar(f"TRAZOS · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")


def guardar_trazos(viewer):
    """Guarda cada capa 'trazos · <id>' como resultados/act3/trazos/<id>.png. Devuelve los ids guardados."""
    from PIL import Image

    s = splits.leer_split()
    capas = [c for c in viewer.layers if c.name.startswith(PREFIJO_TRAZOS)]
    if not capas:
        raise ValueError("No hay capas de trazos: crear una con 'Crear capa de trazos'.")
    carpeta = rutas.RESULTADOS / "act3" / "trazos"
    carpeta.mkdir(parents=True, exist_ok=True)
    ids = []
    for c in capas:
        i = c.name[len(PREFIJO_TRAZOS):]
        if splits.conjunto_de(i, s) != "train":
            raise ValueError(f"{i} no es de entrenamiento: los trazos sólo pueden ir en imágenes de train.")
        lab = np.asarray(c.data).astype(np.uint8)
        if ((lab == 1) | (lab == 2)).any():
            Image.fromarray(lab).save(carpeta / f"{i}.png")
            ids.append(i)
    if not ids:
        raise ValueError("Las capas de trazos están vacías.")
    return ids


def leer_trazos(carpeta=None, progreso=None):
    """(X, y, conteo, diagnóstico) a partir de los PNG de trazos (1 = vaso, 2 = fondo) de imágenes de train.

    El diagnóstico compara los trazos con el gold standard (sólo para analizar el experimento):
    qué fracción de lo marcado como vaso es vaso, qué fracción del fondo es fondo, y qué parte
    del gold standard quedó cubierta.
    """
    from PIL import Image

    from tp3.ml import features

    carpeta = carpeta or rutas.RESULTADOS / "act3" / "trazos"
    s = splits.leer_split()
    Xs, ys, conteo, diag = [], [], {}, {}
    archivos = sorted(carpeta.glob("*.png"))
    if not archivos:
        raise ValueError(f"No hay trazos en {carpeta}.")
    for k, a in enumerate(archivos, 1):
        i = a.stem
        if splits.conjunto_de(i, s) != "train":
            raise ValueError(f"{i} no es de entrenamiento: los trazos sólo pueden ir en imágenes de train.")
        if progreso:
            progreso(f"features de {i} ({k}/{len(archivos)})")
        lab = np.asarray(Image.open(a))
        r = pp.cargar_preprocesada(i)
        v, f = (lab == 1) & r["fov"], (lab == 2) & r["fov"]
        if not (v | f).any():
            continue
        stack, _ = features.calcular_stack(r["img"], r["fov"])
        marcados = v | f
        Xs.append(stack[marcados])
        ys.append(v[marcados].astype(np.uint8))
        conteo[i] = dict(vaso=int(v.sum()), fondo=int(f.sum()))
        diag[i] = dict(vaso_que_es_vaso=round(float(r["gt"][v].mean()), 3) if v.any() else None,
                       fondo_que_es_fondo=round(float((~r["gt"])[f].mean()), 3) if f.any() else None,
                       gt_cubierto=round(float(v[r["gt"]].mean()), 3))
    if not Xs:
        raise ValueError("Los trazos están vacíos.")
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if y.min() == y.max():
        raise ValueError("Hace falta pintar las dos clases: 1 = vaso y 2 = fondo.")
    return X, y, conteo, diag


# Píxeles por clase que usa cada modelo con trazos (submuestra balanceada al azar): con muchos
# píxeles pintados la SVM (libsvm) crece más que cuadráticamente y k-NN se vuelve lento al predecir.
TOPE_POR_CLASE = {"rf": 20000, "knn": 3500, "svm": 3500}


def submuestra_balanceada(y, tope, semilla=0):
    rng = np.random.default_rng(semilla)
    sel = []
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        sel.append(rng.choice(idx, min(tope, idx.size), replace=False))
    return np.sort(np.concatenate(sel))


def referencia_mascara_completa(familia):
    """Dice del modelo entrenado con la máscara completa, en la misma muestra de validación."""
    from tp3.ml import evaluacion as ev, muestreo, segmentacion as sg

    nombre = f"ml_seg_{familia}"
    if not (rutas.MODELOS / f"{nombre}.joblib").exists():
        return None
    modelo, _ = sg.cargar(nombre)
    Xv, yv, gv, _ = muestreo.cargar_muestras(splits.leer_split()["segmentacion"]["val"], "nat")
    _, por_imagen = ev.evaluar(sg.puntaje(modelo, Xv), yv, gv)
    return ev.resumen(por_imagen)["dice"]


def entrenar_con_trazos(viewer=None, familias=("knn", "svm", "rf"), carpeta=None, progreso=None, guardar=True):
    """Entrena cada familia con los píxeles pintados, la evalúa en validación y la compara con la máscara completa.

    Con `viewer`, primero guarda las capas de trazos como PNG; sin él, usa los PNG de `carpeta`
    (por defecto resultados/act3/trazos/). Devuelve el texto del informe.
    """
    from tp3.ml import segmentacion as sg

    avisar = progreso or (lambda m: None)
    if viewer is not None:
        guardar_trazos(viewer)
    carpeta = carpeta or rutas.RESULTADOS / "act3" / "trazos"
    X, y, conteo, diag = leer_trazos(carpeta, avisar)
    n_vaso, n_fondo = int(y.sum()), int((y == 0).sum())
    try:
        nombre_carpeta = carpeta.relative_to(rutas.RAIZ).as_posix()
    except ValueError:
        nombre_carpeta = str(carpeta)
    sufijo = "" if carpeta.name == "trazos" else "_" + carpeta.name.removeprefix("trazos_")
    filas = []
    for fam in familias:
        sel = submuestra_balanceada(y, TOPE_POR_CLASE[fam])
        hiper = _ajustar_hiper(fam, hiper_por_defecto(fam), len(sel))
        avisar(f"entrenando {sg.NOMBRES[fam]} con {len(sel)} de {len(y)} píxeles pintados")
        r = evaluar_en_validacion(
            sg.construir(fam, **hiper), fam, hiper, X[sel], y[sel],
            origen=f"Trazos: entrenado con trazos pintados en napari sobre {len(conteo)} imágenes de train "
                   f"({conteo}); submuestra balanceada de {len(sel)} píxeles; trazos en {nombre_carpeta}/; "
                   f"precisión de los trazos respecto del gold standard: {diag}",
            guardar_como=f"ml_seg_trazos{sufijo}_{fam}" if guardar else None,
            columnas_extra=dict(tratamiento_desbalance=f"submuestra balanceada 1:1 de los trazos "
                                                       f"(hasta {TOPE_POR_CLASE[fam]} por clase)"))
        avisar(f"comparando {sg.NOMBRES[fam]} con su versión de máscara completa")
        r["dice_mascara_completa"] = referencia_mascara_completa(fam)
        filas.append(r)
    lineas = [_tabla(filas, f"TRAZOS ({nombre_carpeta}) · {n_vaso + n_fondo} píxeles pintados ({n_vaso} vaso, "
                            f"{n_fondo} fondo) en {len(conteo)} imágenes: {', '.join(conteo)}"), "",
              "Comparación con la máscara completa de las 28 imágenes (misma muestra de validación):"]
    for f in filas:
        ref = f["dice_mascara_completa"]
        lineas.append(f"  {sg.NOMBRES[f['familia']]:15s} trazos {f['dice']:.3f}   máscara completa "
                      + (f"{ref:.3f}   diferencia {f['dice'] - ref:+.3f}" if ref is not None else "(sin modelo)"))
    lineas += ["", "Precisión de los trazos respecto del gold standard (sólo para analizar el experimento):"]
    for i, d in diag.items():
        lineas.append(f"  {i}: lo pintado como vaso es vaso en un {d['vaso_que_es_vaso']:.0%}; fondo correcto "
                      f"{d['fondo_que_es_fondo']:.0%}; cubre el {d['gt_cubierto']:.0%} de los vasos")
    if min(d["vaso_que_es_vaso"] for d in diag.values() if d["vaso_que_es_vaso"] is not None) < 0.7:
        lineas.append("  ATENCIÓN: una parte grande de los trazos de vaso cae sobre fondo (pincel más ancho que los "
                      "vasos). Conviene pincel de 1-2 px sobre la línea central de cada vaso.")
    lineas += ["", "Registrado en resultados/resultados_tp3.csv" +
               ("; modelos guardados como '… (trazos)'. Verlos en ML clásico › Actualizar lista de modelos."
                if guardar else "."), "Para la figura de anotación: pixi run act3-figuras"]
    return "\n".join(lineas)
