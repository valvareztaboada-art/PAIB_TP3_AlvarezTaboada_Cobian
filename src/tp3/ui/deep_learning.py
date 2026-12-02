"""Secciones de inferencia, degradaciones y resultados de las Act. 5–8."""
import shutil
from functools import lru_cache

import numpy as np
import pandas as pd
from napari.utils.colormaps import DirectLabelColormap
from qtpy.QtWidgets import QComboBox, QFileDialog, QLabel, QPushButton, QVBoxLayout, QWidget

from tp3 import datos, degradaciones as dg, metricas, postproceso, preproceso, rutas, splits
from tp3.dl import cnn, unet
from tp3.dl.comun import dispositivo, leer_json
from tp3.evaluacion_final import ACT7, ACT8, RF, pool_items, prob_dl


class HerramientasDL:
    def __init__(self, viewer, informar):
        self.viewer = viewer
        self.informar = informar
        self.dev = dispositivo("cpu")
        split = splits.leer_split()
        self.ids = split["segmentacion"]["val"] + sorted(
            split["segmentacion"]["train"] + split["test"])
        self.seg = self._pagina()
        self.seg_id = self._combo(self.seg, "Imagen HRF", self.ids)
        self.seg_modelo = self._combo(self.seg, "U-Net", ("Mejor en validación", "dl_seg_base",
                                                        "dl_seg_sin_skip", "dl_seg_aumento"))
        self._boton(self.seg, "Cargar pesos y segmentar", self.segmentar)

        self.clf = self._pagina()
        self.clf_id = self._combo(self.clf, "Imagen HRF", self.ids)
        self.clf_modelo = self._combo(self.clf, "Modelo", ("Mejor en validación", *cnn.FAMILIAS))
        self._boton(self.clf, "Clasificar y mostrar activaciones", self.clasificar)

        self.deg = self._pagina()
        self.deg_id = self._combo(self.deg, "Imagen HRF", splits.leer_split()["segmentacion"]["val"])
        self.deg_tipo = self._combo(self.deg, "Degradación", list(dg.PARAMETROS))
        self._boton(self.deg, "Mostrar original, degradada y corregida", self.degradar)

        self.comp = self._pagina()
        self.comp_id = self._combo(self.comp, "Imagen de test", splits.leer_split()["test"])
        self._boton(self.comp, "Mostrar probabilidad, errores y entropía", self.comparar)
        self._boton(self.comp, "Mostrar matriz y curva de eficiencia", self.resumen_comparacion)
        self._boton(self.comp, "Exportar el CSV acumulativo", self.exportar)

        self.rob = self._pagina()
        casos = sorted({x["case_id"] for x in pool_items()})
        self.pool_id = self._combo(self.rob, "Caso del pool TP1", casos)
        self._boton(self.rob, "Mostrar máscaras del pool por modelo y versión", self.mostrar_pool)
        self._boton(self.rob, "Mostrar tabla y gráfico de robustez en HRF", self.resumen_robustez)

    @staticmethod
    def _pagina():
        w = QWidget()
        w.setLayout(QVBoxLayout())
        return w

    @staticmethod
    def _combo(w, nombre, opciones):
        w.layout().addWidget(QLabel(nombre))
        combo = QComboBox()
        combo.addItems(list(opciones))
        w.layout().addWidget(combo)
        return combo

    def _boton(self, w, texto, accion):
        def correr():
            try:
                accion()
            except FileNotFoundError as e:
                self.informar(f"No se encuentra el archivo requerido.\n{e}")
            except Exception as e:
                self.informar(f"{texto}\n{type(e).__name__}: {e}")
        boton = QPushButton(texto)
        boton.clicked.connect(correr)
        w.layout().addWidget(boton)

    def _original(self, clave, r):
        self.viewer.add_image(r["rgb"], rgb=True, name=f"HRF · {clave}")

    @staticmethod
    def _mejor(act):
        return leer_json(rutas.RESULTADOS / act / "seleccion.json")["mejor"]

    @lru_cache(maxsize=2)
    def _unet(self, nombre):
        return unet.cargar(nombre, self.dev)

    @lru_cache(maxsize=2)
    def _cnn(self, nombre):
        return cnn.cargar(nombre, self.dev)

    def segmentar(self):
        clave, n = self.seg_id.currentText(), self.seg_modelo.currentText()
        if n == "Mejor en validación":
            n = self._mejor("act5")
        r = preproceso.cargar_preprocesada(clave)
        par = self._unet(n)
        prob = prob_dl(par, r["img"], r["fov"])
        params = par[1]["postproceso"]
        mask = postproceso.postprocesar(prob, r["fov"], **params)
        self._original(clave, r)
        self.viewer.add_image(prob, name=f"{n} · probabilidad", colormap="viridis",
                              contrast_limits=(0, 1), visible=False)
        self.viewer.add_labels(mask.astype(np.uint8), name=f"{n} · vasos")
        self.informar(f"{clave} · {n}\nUmbral y limpieza en validación: {params}")

    def clasificar(self):
        clave, n = self.clf_id.currentText(), self.clf_modelo.currentText()
        if n == "Mejor en validación":
            n = self._mejor("act6")
        r = preproceso.cargar_preprocesada(clave)
        p, img, mapas = cnn.predecir(*self._cnn(n), r["img"], r["fov"], mapas=True)
        self.viewer.add_image(img, name=f"{clave} · entrada CNN", contrast_limits=(0, 1))
        for capa, canales in mapas.items():
            for k, mapa in enumerate(canales[:4]):
                escala = (img.shape[0]/mapa.shape[0], img.shape[1]/mapa.shape[1])
                self.viewer.add_image(mapa, name=f"{n} · {capa} · canal {k}", scale=escala,
                                      colormap="magma", visible=False)
        self.informar(f"{clave} · {n}\nPredicción: {datos.CLASES[p.argmax()]}\n"
                      + "\n".join(f"{c}: {x:.1%}" for c, x in zip(datos.CLASES, p)))

    def degradar(self):
        clave, tipo = self.deg_id.currentText(), self.deg_tipo.currentText()
        r = preproceso.cargar_preprocesada(clave)
        fov = r["fov"]
        x = dg.degradar(r["img"], tipo, np.random.default_rng(42))
        x = preproceso.rellenar_fuera_fov(x, fov)
        self.viewer.add_image(r["img"], name=f"{clave} · verde original", contrast_limits=(0, 1), visible=False)
        self.viewer.add_image(x, name=f"{clave} · {tipo}", contrast_limits=(0, 1), visible=False)
        self.viewer.add_image(dg.corregir(x, tipo, fov), name=f"{clave} · corregida", contrast_limits=(0, 1))
        self.informar(f"{tipo} · degradación: {dg.PARAMETROS[tipo]}\nCorrección: {dg.CORRECCIONES[tipo]}")

    def comparar(self):
        clave, mejor = self.comp_id.currentText(), self._mejor("act5")
        mapas = []
        for nombre in (RF, mejor):
            with np.load(ACT7 / "mapas" / f"{clave}_{nombre}.npz") as z:
                mapas.append((nombre, z["prob"].astype(np.float32), z["mask"]))
        r = preproceso.cargar_preprocesada(clave)
        self._original(clave, r)
        paleta = DirectLabelColormap(color_dict={None: (0,0,0,0), 0: (0,0,0,0),
            1: (0.1,0.85,0.35,1), 2: (0.95,0.25,0.15,1), 3: (0.15,0.5,1,1)})
        for nombre, p, m in mapas:
            self.viewer.add_image(p, name=f"{nombre} · probabilidad", colormap="viridis",
                                  contrast_limits=(0,1), visible=False)
            self.viewer.add_image(metricas.entropia(p)*r["fov"], name=f"{nombre} · entropía",
                                  colormap="inferno", contrast_limits=(0,1), visible=False)
            mapa = metricas.mapa_tp_fp_fn(m, r["gt"], r["fov"])
            self.viewer.add_labels(mapa, name=f"{nombre} · TP FP FN", colormap=paleta,
                                   opacity=0.75, visible=nombre == mejor)
        tabla = pd.read_csv(ACT7 / "segmentacion_por_imagen.csv")
        cols = ["modelo", "dice", "iou", "sensibilidad", "especificidad"]
        self.informar(f"{clave} · verde TP / rojo FP / azul FN\n"
                      + tabla.loc[tabla.imagen_id == clave, cols].round(3).to_string(index=False))

    def _figura(self, ruta):
        from PIL import Image
        with Image.open(ruta) as a:
            self.viewer.add_image(np.array(a.convert("RGB")), rgb=True, name=ruta.stem)

    def resumen_comparacion(self):
        for nombre in ("confusion_test", "eficiencia"):
            self._figura(ACT7 / f"{nombre}.png")
        self.informar("Matrices de confusión por imagen y curva de eficiencia en test.")

    def resumen_robustez(self):
        ruta = ACT8 / "tabla_robustez.csv"
        d = pd.read_csv(ruta)
        self._figura(ACT8 / "robustez.png")
        cols = ["modelo", "degradacion", "delta_degradada", "delta_correccion"]
        self.informar(d[cols].round(3).to_string(index=False))

    def mostrar_pool(self):
        caso = self.pool_id.currentText()
        for version in ("original_pool", "corregida"):
            with np.load(ACT8 / "pool" / f"{caso}_{version}.npz") as z:
                vis = version == "original_pool"
                self.viewer.add_image(z["img"], name=f"{caso} · {version}", visible=vis)
                for k in z.files:
                    if k.endswith("_mask"):
                        self.viewer.add_labels(z[k].astype(np.uint8), name=f"{version} · {k[:-5]}", visible=False)
        self.informar(f"{caso} · evaluación cualitativa de imágenes y máscaras del conjunto externo.")

    def exportar(self):
        ruta, _ = QFileDialog.getSaveFileName(self.comp, "Exportar resultados", "resultados_tp3.csv",
                                              "Archivos CSV (*.csv)")
        if ruta:
            from pathlib import Path
            if Path(ruta).resolve() != rutas.CSV_RESULTADOS.resolve():
                shutil.copy2(rutas.CSV_RESULTADOS, ruta)
            self.informar(f"Resultados exportados a {ruta}")
