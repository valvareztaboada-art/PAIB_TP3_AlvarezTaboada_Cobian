"""Act. 4 en el widget: descriptores por imagen (solapa Descriptores) y clasificación con ML clásico
(solapa Clasificar).

SeccionDescriptoresImagen   ROIs, máscara predicha fuera de fold y vector de descriptores de una
                            imagen HRF, comparado con las medianas de cada grupo.
SeccionClasificarML         resultados de la CV anidada y clasificación de una imagen: la predicción
                            fuera de fold (honesta) y la del modelo final calculada en el momento.
"""

import traceback

import numpy as np
import pandas as pd

from tp3 import datos, descriptores_imagen as di, preproceso as pp, rois as R, splits
from tp3.ml import clasificacion as cl, mascaras_oof as oof

NOMBRE_GRUPO = {"sano": "sano", "glaucoma": "glaucoma", "rd": "retinopatía diabética"}
CAPA_ROIS = "ROIs Act. 4 · "
CAPA_MASCARA = "vasos predichos fuera de fold · "


def _combo_imagenes():
    from qtpy.QtWidgets import QComboBox

    combo = QComboBox()
    try:
        s = splits.leer_split()
        for i in datos.listar_ids():
            combo.addItem(f"{i} · {NOMBRE_GRUPO[datos.grupo_de(i)]} · {'test' if i in s['test'] else 'desarrollo'}", i)
    except Exception:  # noqa: BLE001  sin datos todavía
        pass
    return combo


def _asegurar_imagen(viewer, i):
    r = pp.cargar_preprocesada(i)
    nombre = f"{i} · canal verde"
    if nombre not in viewer.layers:
        viewer.add_image(r["img"], name=nombre, colormap="gray", contrast_limits=(0, 1))
    for c in viewer.layers:
        if c.name.endswith("· canal verde"):
            c.visible = c.name == nombre
    return r


def _mostrar_rois(viewer, i, r):
    m = R.rois_imagen(i, r["fov"])
    nombre = CAPA_ROIS + i
    if nombre in viewer.layers:
        viewer.layers.remove(nombre)
    capa = viewer.add_labels(R.etiquetas(m), name=nombre, opacity=0.35)
    try:  # napari 0.5: colores fijos por etiqueta
        from napari.utils.colormaps import DirectLabelColormap

        capa.colormap = DirectLabelColormap(color_dict={0: "transparent", 1: "#eb6834", 2: "#1fc7d4",
                                                        3: "#9a9a9a", None: "transparent"})
    except Exception:  # noqa: BLE001
        pass
    return m


class SeccionDescriptoresImagen:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget

        from tp3.ui.ml_seg import _boton

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        ayuda = QLabel("Vector de descriptores de una imagen HRF (Act. 4): vasculares por ROI desde el gold standard "
                       "o desde la máscara predicha fuera de fold (la predijo un Random Forest que no vio la imagen), "
                       "y textura (LBP, Gabor, Wavelet, GLCM). Las ROIs salen de config/landmarks.csv.")
        ayuda.setWordWrap(True)
        lay.addWidget(ayuda)
        form = QFormLayout()
        lay.addLayout(form)
        self.imagen = _combo_imagenes()
        form.addRow("Imagen", self.imagen)
        self.mascara = QComboBox()
        self.mascara.addItems(["predicha fuera de fold", "gold standard"])
        form.addRow("Vasos desde", self.mascara)
        _boton("Mostrar ROIs (peripapilar, macular, periferia)", self.rois, lay)
        _boton("Mostrar la máscara predicha fuera de fold", self.mostrar_mascara, lay)
        _boton("Calcular descriptores y comparar con los grupos", self.calcular, lay)

    def rois(self):
        try:
            i = self.imagen.currentData()
            r = _asegurar_imagen(self.viewer, i)
            m = _mostrar_rois(self.viewer, i, r)
            area = {k: int(v.sum()) for k, v in m.items()}
            self.informar(f"ROIs · {i}\nnaranja = peripapilar (1-2 radios de disco), cian = macular (1 diámetro de "
                          f"disco alrededor de la fóvea), gris = periferia.\nÁrea (px): {area}")
        except Exception as e:  # noqa: BLE001
            self.informar(f"ROIs · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def mostrar_mascara(self):
        try:
            i = self.imagen.currentData()
            _asegurar_imagen(self.viewer, i)
            nombre = CAPA_MASCARA + i
            if nombre not in self.viewer.layers:
                self.viewer.add_labels(oof.cargar_mascara(i).astype(np.uint8), name=nombre, opacity=0.6)
            tipo, k = oof.origen(i)
            quien = "el modelo final de la Act. 3 (no vio el test)" if tipo == "test" else \
                f"un Random Forest entrenado sin el fold {k}"
            self.informar(f"MÁSCARA FUERA DE FOLD · {i}\nLa predijo {quien}.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"MÁSCARA FUERA DE FOLD · ERROR\n{e}")

    def calcular(self):
        try:
            i = self.imagen.currentData()
            r = _asegurar_imagen(self.viewer, i)
            m = _mostrar_rois(self.viewer, i, r)
            version = "pred" if self.mascara.currentIndex() == 0 else "gt"
            mascara = oof.cargar_mascara(i) if version == "pred" else r["gt"]
            vec = dict(di.vasculares(mascara, m), **di.textura(r["img"], m))
            tex, vasc = cl.leer_descriptores()
            ref = pd.concat([tex.set_index("imagen_id"),
                             vasc[vasc.version == version].set_index("imagen_id").drop(columns=["grupo", "conjunto",
                                                                                                 "fold", "version"])],
                            axis=1)
            ref = ref[ref.conjunto == "desarrollo"]
            medianas = ref.groupby("grupo")[list(vec)].median()
            lineas = [f"DESCRIPTORES · {i} ({NOMBRE_GRUPO[datos.grupo_de(i)]}) · vasos desde "
                      f"{'la máscara predicha' if version == 'pred' else 'el gold standard'}",
                      f"{'descriptor':38s} {'imagen':>9s} {'sano':>9s} {'glauc.':>9s} {'RD':>9s}"]
            for c in [c for c in vec if c.startswith("vasc_")]:
                lineas.append(f"{c:38s} {vec[c]:9.3f} " + " ".join(f"{medianas.loc[g, c]:9.3f}" for g in datos.CLASES))
            lineas.append("(medianas de las 36 imágenes de desarrollo; las 80 de textura están en "
                          "resultados/act4/descriptores_textura.csv)")
            self.informar("\n".join(lineas))
        except Exception as e:  # noqa: BLE001
            self.informar(f"DESCRIPTORES · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")


class SeccionClasificarML:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget

        from tp3.ui.ml_seg import _boton

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        ayuda = QLabel("Clasificación por imagen con k-NN, SVM y Random Forest (Act. 4). Para una imagen de "
                       "desarrollo se muestra la predicción fuera de fold de la CV anidada (el modelo no la vio) y la "
                       "del modelo final (que sí la vio al entrenar). Las de test sólo con el modelo final; su "
                       "evaluación es la de la Act. 7.")
        ayuda.setWordWrap(True)
        lay.addWidget(ayuda)
        form = QFormLayout()
        lay.addLayout(form)
        self.imagen = _combo_imagenes()
        form.addRow("Imagen", self.imagen)
        self.modelo = QComboBox()
        for fam in ("rf", "svm", "knn"):
            mejor = False
            try:
                mejor = cl.cargar_final(f"ml_clf_{fam}")[1].get("es_el_mejor", False)
            except Exception:  # noqa: BLE001  modelos todavía no entrenados
                pass
            self.modelo.addItem(cl.NOMBRES[fam] + (" (el mejor en la CV)" if mejor else ""), fam)
            if mejor:
                self.modelo.setCurrentIndex(self.modelo.count() - 1)
        form.addRow("Modelo", self.modelo)
        _boton("Clasificar la imagen", self.clasificar, lay)
        _boton("Ver resultados de la validación cruzada", self.resultados, lay)

    def resultados(self):
        try:
            t = pd.read_csv(cl.CARPETA / "cv_resumen.csv")
            lineas = ["VALIDACIÓN CRUZADA ANIDADA · accuracy balanceada en validación (36 imágenes de desarrollo)",
                      f"{'features':16s} {'modelo':28s} {'5 folds split':>15s} {'10 particiones':>15s} {'train':>6s}"]
            for r in t.itertuples():
                lineas.append(f"{r.conjunto:16s} {r.modelo:28s} {r.acc_bal_media:7.2f} ± {r.acc_bal_desvio:4.2f}  "
                              f"{r.acc_bal_particiones_media:7.2f} ± {r.acc_bal_particiones_desvio:4.2f} "
                              f"{r.acc_train_media:6.2f}")
            lineas.append("Azar = 0,33. Figuras y discusión en resultados/act4/.")
            self.informar("\n".join(lineas))
        except Exception as e:  # noqa: BLE001
            self.informar(f"CLASIFICACIÓN · ERROR\n{e}\nCorrer `pixi run act4-clasificacion`.")

    def clasificar(self):
        try:
            i, fam = self.imagen.currentData(), self.modelo.currentData()
            modelo, meta = cl.cargar_final(f"ml_clf_{fam}")
            conj = meta["conjunto_features"]
            r = _asegurar_imagen(self.viewer, i)
            m = _mostrar_rois(self.viewer, i, r)
            version = "pred" if conj.endswith("pred") else ("gt" if conj.endswith("gt") else None)
            vec = di.textura(r["img"], m)
            if version:
                vec.update(di.vasculares(oof.cargar_mascara(i) if version == "pred" else r["gt"], m))
            X = np.array([[vec[c] for c in meta["features"]]], float)
            proba = modelo.predict_proba(X)[0]
            clases = list(modelo.classes_)
            real = datos.grupo_de(i)
            es_test = i in splits.leer_split()["test"]
            lineas = [f"CLASIFICACIÓN · {i} · real: {NOMBRE_GRUPO[real]} · {cl.NOMBRES[fam]} con '{conj}'",
                      "Modelo final (entrenado con las 36 de desarrollo"
                      + (", NO vio esta imagen):" if es_test else ", SÍ vio esta imagen: no sirve para evaluar):"),
                      "   " + "   ".join(f"{NOMBRE_GRUPO[c]} {p:.2f}" for c, p in zip(clases, proba))
                      + f"   -> {NOMBRE_GRUPO[clases[int(np.argmax(proba))]]}"]
            if not es_test:
                p = pd.read_csv(cl.CARPETA / "predicciones_oof.csv")
                p = p[(p.imagen_id == i) & (p.familia == fam) & (p.conjunto == conj)].iloc[0]
                lineas += [f"Fuera de fold (CV anidada, fold {int(p.fold)}; el modelo no vio la imagen):",
                           "   " + "   ".join(f"{NOMBRE_GRUPO[c]} {p[f'prob_{c}']:.2f}" for c in datos.CLASES)
                           + f"   -> {NOMBRE_GRUPO[p.prediccion]}  "
                           + ("✓" if p.prediccion == real else "✗")]
            else:
                lineas.append("Imagen de test: la evaluación del clasificador en test se hace en la Act. 7.")
            elegidas = meta.get("features_elegidas", [])
            lineas.append(f"Features que usa el modelo final ({len(elegidas)}): " + ", ".join(elegidas[:10])
                          + (" …" if len(elegidas) > 10 else ""))
            self.informar("\n".join(lineas))
        except Exception as e:  # noqa: BLE001
            self.informar(f"CLASIFICACIÓN · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

