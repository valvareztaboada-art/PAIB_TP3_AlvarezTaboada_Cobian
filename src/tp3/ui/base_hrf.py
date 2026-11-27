"""Sección Datos › Base HRF: cargar una imagen con su gold standard y su FOV como capas.

Usa las imágenes preprocesadas de data/procesado/; si falta alguna, la genera en
el momento. Si HRF no está descargada, indica correr `pixi run datos`. Informa
grupo, conjunto del split y desbalance vaso / fondo.
"""

import traceback

import numpy as np

from tp3 import datos, preproceso as pp, rutas, splits


def _desbalance():
    import pandas as pd

    ruta = rutas.RESULTADOS / "act1" / "desbalance.csv"
    return pd.read_csv(ruta) if ruta.exists() else None


class SeccionBaseHRF:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QCheckBox, QComboBox, QFormLayout, QPushButton, QVBoxLayout, QWidget

        self.viewer, self.informar = viewer, informar
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        form = QFormLayout()
        lay.addLayout(form)

        self.imagen = QComboBox()
        try:
            self.split = splits.leer_split()
        except Exception:  # noqa: BLE001  sin split todavía
            self.split = None
        # La lista sale del manifiesto (versionado), así aparece aunque HRF no
        # esté descargada; al cargar una imagen se avisa qué correr.
        import pandas as pd

        ids = pd.read_csv(rutas.MANIFEST).imagen_id.tolist() if rutas.MANIFEST.exists() else []
        self.hrf_presente = rutas.HRF_IMAGENES.exists()
        for i in ids:
            conjunto = splits.conjunto_de(i, self.split) if self.split else "-"
            self.imagen.addItem(f"{i} · {datos.grupo_de(i)} · {conjunto}", i)
        form.addRow("Imagen", self.imagen)
        self.color = QCheckBox("Agregar también la imagen color")
        self.color.setChecked(True)
        lay.addWidget(self.color)
        for texto, accion in (
            ("Cargar imagen, gold standard y FOV", self.cargar),
            ("Resumen de desbalance por grupo", self.resumen),
        ):
            b = QPushButton(texto)
            b.clicked.connect(accion)
            lay.addWidget(b)
        if not self.hrf_presente:
            self.informar("BASE HRF · FALTAN DATOS\nNo se encontró HRF en data/HRF/raw.\n\n"
                          "Correr en la terminal:  pixi run datos\n"
                          "(descarga la base del sitio oficial, la verifica y genera las imágenes preprocesadas).")

    def cargar(self):
        try:
            i = self.imagen.currentData()
            if i is None:
                raise ValueError("No hay imágenes HRF disponibles.")
            cfg = pp.leer_config()
            p = cfg["parametros"]
            nueva = not pp.en_cache(i, p)
            # Si falta en data/procesado/ (o es de otra configuración) se genera ahora.
            r = pp.cargar_preprocesada(i, cfg)
            origen = (f"preprocesada ({p['canal']}, ×{p['factor']}, normalizada en el FOV)"
                      + (" · generada ahora y guardada en data/procesado/" if nueva else ""))
            img, nombre_img = r["img"], f"{i} · canal {p['canal']}"
            rgb, gt, fov = r["rgb"], r["gt"], r["fov"]
            limites = (0, 1)
            if self.color.isChecked():
                self.viewer.add_image(rgb, name=f"{i} · color", rgb=True, visible=False)
            self.viewer.add_image(img, name=nombre_img, colormap="gray", contrast_limits=limites)
            capa_fov = self.viewer.add_labels(fov.astype(np.uint8), name=f"{i} · FOV", opacity=0.8)
            capa_fov.contour = 3  # sólo el borde del campo, para no teñir la retina
            self.viewer.add_labels(gt.astype(np.uint8), name=f"{i} · gold standard", opacity=0.6)
            self.viewer.reset_view()
            n_fov, n_vaso = int(fov.sum()), int(gt.sum())
            conjunto = splits.conjunto_de(i, self.split) if self.split else "-"
            fold = splits.fold_de(i, self.split) if self.split else None
            self.informar(
                f"BASE HRF · {i}\n"
                f"Grupo: {datos.grupo_de(i)}   Conjunto: {conjunto}" + (f" (fold {fold})" if fold is not None else "") + "\n"
                f"Versión: {origen}\n"
                f"Tamaño: {img.shape[1]} × {img.shape[0]} px\n"
                f"Vaso dentro del FOV: {n_vaso} de {n_fov} px = {n_vaso / n_fov:.2%} "
                f"(~1 píxel de vaso cada {(n_fov - n_vaso) / max(n_vaso, 1):.1f} de fondo)\n\n"
                "Fuera del FOV no se entrena ni se evalúa."
            )
        except FileNotFoundError as e:
            self.informar(f"BASE HRF · FALTAN DATOS\n{e}\n\nCorrer en la terminal:  pixi run datos\n"
                          "(descarga HRF, la verifica y genera las imágenes preprocesadas).")
        except Exception as e:  # noqa: BLE001
            self.informar(f"BASE HRF · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def resumen(self):
        d = _desbalance()
        if d is None:
            self.informar("Falta resultados/act1/desbalance.csv: correr `pixi run preprocesar`.")
            return
        t = d.groupby("grupo")["fraccion_vaso_fov"].agg(["mean", "std", "min", "max"]) * 100
        lineas = ["DESBALANCE VASO / FONDO (resolución de trabajo, dentro del FOV)", "",
                  f"{'grupo':10s} {'media':>7s} {'desvío':>7s} {'mín':>7s} {'máx':>7s}"]
        for g, f in t.iterrows():
            lineas.append(f"{g:10s} {f['mean']:6.2f}% {f['std']:6.2f}% {f['min']:6.2f}% {f['max']:6.2f}%")
        lineas += ["", f"Global: {d['fraccion_vaso_fov'].mean():.2%} de vaso  ->  ~1 píxel de vaso cada "
                       f"{d['razon_fondo_vaso'].mean():.1f} de fondo.",
                   "Detalle por imagen: resultados/act1/desbalance.csv"]
        self.informar("\n".join(lineas))
