"""Sección Datos › Base HRF: cargar una imagen con su gold standard y su FOV como capas.

Usa las imágenes preprocesadas (data/procesado/) si existen; si no, la versión
nativa. Informa grupo, conjunto del split y desbalance vaso / fondo.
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
        try:
            ids = datos.listar_ids()
        except Exception:  # noqa: BLE001  HRF no descargada
            ids = []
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
        if not ids:
            self.informar("Base HRF no encontrada en data/HRF/raw: ver la sección Datos del README.")

    def cargar(self):
        try:
            i = self.imagen.currentData()
            if i is None:
                raise ValueError("No hay imágenes HRF disponibles.")
            try:
                cfg = pp.leer_config()
                r = pp.cargar_preprocesada(i, cfg)
                origen = f"preprocesada ({cfg['parametros']['canal']}, ×{cfg['parametros']['factor']}, normalizada en el FOV)"
                img, nombre_img = r["img"], f"{i} · canal {cfg['parametros']['canal']}"
                rgb, gt, fov = r["rgb"], r["gt"], r["fov"]
                limites = (0, 1)
            except (FileNotFoundError, ValueError) as e:
                rgb, gt, fov = datos.cargar(i)
                gt = gt & fov
                img, nombre_img, limites = rgb[..., 1], f"{i} · canal verde (nativo)", (0, 255)
                origen = f"nativa (sin caché de preproceso: {e})"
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
