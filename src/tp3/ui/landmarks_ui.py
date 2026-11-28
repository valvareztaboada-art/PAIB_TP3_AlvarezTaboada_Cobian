"""Sección Datos › Disco óptico y fóvea: revisar y corregir los landmarks de cada imagen.

Muestra la imagen preprocesada con dos puntos editables (disco en rojo, fóvea en cian) y
un círculo con el diámetro del disco. Se corrigen arrastrando los puntos y se guardan en
config/landmarks.csv, marcando la imagen como revisada.
"""

import traceback

import numpy as np

from tp3 import datos, landmarks, preproceso as pp, rutas, splits

CAPA_PUNTOS = "landmarks · "
CAPA_DISCO = "diámetro del disco · "
CAPA_EXPERTOS = "expertos A y B · "


class SeccionLandmarks:
    def __init__(self, viewer, informar):
        from qtpy.QtWidgets import QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget

        self.viewer, self.informar = viewer, informar
        self.actual = None
        self.widget = QWidget()
        lay = QVBoxLayout(self.widget)
        ayuda = QLabel(
            "Para la Act. 4 (ROIs peripapilar, macular y periferia).\n"
            "1) Cargar una imagen: punto rojo = centro del disco óptico (expertos de HRF), punto cian = fóvea "
            "(propuesta automática: el centro de la zona oscura de la mácula).\n"
            "2) Si un punto está mal: con la capa de landmarks seleccionada, modo flecha 'select points' (o tecla "
            "3), arrastrarlo al lugar correcto.\n"
            "3) 'Guardar y pasar a la siguiente pendiente'. Las imágenes marcadas con ⚠ necesitan atención.")
        ayuda.setWordWrap(True)
        lay.addWidget(ayuda)
        form = QFormLayout()
        lay.addLayout(form)
        self.imagen = QComboBox()
        form.addRow("Imagen", self.imagen)
        self.estado = QLabel()
        lay.addWidget(self.estado)
        from tp3.ui.ml_seg import _boton

        _boton("Cargar imagen con disco y fóvea", self.cargar, lay)
        _boton("Guardar y pasar a la siguiente pendiente", self.guardar_y_siguiente, lay)
        _boton("Guardar sin avanzar", self.guardar, lay)
        self.refrescar()

    # -- lista y estado
    def _tabla(self):
        try:
            return landmarks.leer()
        except FileNotFoundError:
            return None

    def refrescar(self, seleccionar=None):
        t = self._tabla()
        self.imagen.blockSignals(True)
        self.imagen.clear()
        if t is None:
            self.estado.setText("Falta config/landmarks.csv: correr `pixi run landmarks`.")
            self.imagen.blockSignals(False)
            return
        try:
            s = splits.leer_split()
        except Exception:  # noqa: BLE001
            s = None
        for _, r in t.iterrows():
            marca = "✓" if r.revisado else ("⚠" if self._sospechosa(r) else "·")
            conjunto = splits.conjunto_de(r.imagen_id, s) if s else ""
            self.imagen.addItem(f"{marca} {r.imagen_id} · {datos.grupo_de(r.imagen_id)} · {conjunto}", r.imagen_id)
        if seleccionar is not None:
            k = self.imagen.findData(seleccionar)
            if k >= 0:
                self.imagen.setCurrentIndex(k)
        self.imagen.blockSignals(False)
        self.estado.setText(f"Revisadas: {int(t.revisado.sum())} de {len(t)}   (✓ revisada · ⚠ revisar con atención · "
                            "· pendiente)")

    @staticmethod
    def _sospechosa(r):
        d = np.hypot(r.fovea_fila - r.disco_fila, r.fovea_col - r.disco_col) / r.disco_diam
        return bool(r.nota) or not (2.0 <= d <= 3.0) or np.isnan(d)

    # -- capas
    def _quitar_capas(self):
        for c in list(self.viewer.layers):
            if c.name.startswith((CAPA_PUNTOS, CAPA_DISCO, CAPA_EXPERTOS)):
                self.viewer.layers.remove(c)

    def cargar(self, i=None):
        try:
            i = i or self.imagen.currentData()
            t = self._tabla().set_index("imagen_id")
            r = t.loc[i]
            cfg = pp.leer_config()
            f = cfg["parametros"]["factor"]
            img = pp.cargar_preprocesada(i, cfg)["img"]
            self._quitar_capas()
            nombre_img = f"{i} · canal verde"
            if nombre_img not in self.viewer.layers:
                self.viewer.add_image(img, name=nombre_img, colormap="gray", contrast_limits=(0, 1))
            for c in self.viewer.layers:  # sólo esta imagen visible
                if c.name.endswith("· canal verde"):
                    c.visible = c.name == nombre_img
            disco = (r.disco_fila / f, r.disco_col / f)
            radio = r.disco_diam / f / 2
            # Elipse de napari como 4 vértices del rectángulo que la contiene.
            esquinas = np.array([[disco[0] - radio, disco[1] - radio], [disco[0] - radio, disco[1] + radio],
                                 [disco[0] + radio, disco[1] + radio], [disco[0] + radio, disco[1] - radio]])
            self.viewer.add_shapes([esquinas], shape_type="ellipse", name=CAPA_DISCO + i, edge_color="#eb6834",
                                   face_color="transparent", edge_width=3)
            m = __import__("pandas").read_csv(rutas.MANIFEST).set_index("imagen_id").loc[i]
            if bool(m.get("disco_discrepancia", False)):
                pts = np.array([[m.disco_A_fila / f, m.disco_A_col / f], [m.disco_B_fila / f, m.disco_B_col / f]])
                self.viewer.add_points(pts, name=CAPA_EXPERTOS + i, size=10, face_color="yellow",
                                       features={"experto": ["A", "B"]},
                                       text={"string": "{experto}", "color": "yellow", "size": 9,
                                             "anchor": "center", "translation": [0, 22]})
            fovea = (r.fovea_fila / f, r.fovea_col / f)
            capa = self.viewer.add_points(
                np.array([disco, fovea]), name=CAPA_PUNTOS + i, size=22, face_color=["#e34948", "#1fc7d4"],
                border_color="white", features={"punto": ["disco", "fóvea"]},
                text={"string": "{punto}", "color": "white", "size": 9, "anchor": "center", "translation": [-28, 0]})
            capa.mode = "select"
            self.viewer.layers.selection.active = capa
            self.viewer.reset_view()
            self.actual = i
            d = np.hypot(*(np.subtract(fovea, disco))) / (2 * radio)
            avisos = []
            if r.nota:
                avisos.append(f"⚠ {r.nota}: puntos amarillos = posición de cada experto; elegir dónde está el disco.")
            if not (2.0 <= d <= 3.0):
                avisos.append(f"⚠ la fóvea propuesta está a {d:.2f} diámetros de disco (lo habitual es 2-3): revisarla.")
            self.informar(
                f"DISCO Y FÓVEA · {i} ({datos.grupo_de(i)}){'  ✓ ya revisada' if r.revisado else ''}\n"
                f"Disco: {r.origen_disco} · Fóvea: {r.origen_fovea} · distancia {d:.2f} diámetros de disco\n"
                + ("\n".join(avisos) + "\n" if avisos else "")
                + "Si los puntos están bien: 'Guardar y pasar a la siguiente pendiente'. Si no: arrastrarlos (modo "
                  "flecha) y guardar.")
        except Exception as e:  # noqa: BLE001
            self.informar(f"DISCO Y FÓVEA · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def guardar(self):
        try:
            if self.actual is None:
                raise ValueError("Primero cargar una imagen.")
            i = self.actual
            capa = self.viewer.layers[CAPA_PUNTOS + i]
            datos_pts = np.asarray(capa.data)
            if len(datos_pts) != 2:
                raise ValueError("La capa debe tener exactamente 2 puntos (disco y fóvea). Volver a cargar la imagen.")
            f = pp.leer_config()["parametros"]["factor"]
            puntos = dict(zip(capa.features["punto"], datos_pts))
            landmarks.actualizar(i, disco=tuple(puntos["disco"] * f), fovea=tuple(puntos["fóvea"] * f))
            self.refrescar(seleccionar=i)
            self.informar(f"DISCO Y FÓVEA · {i} guardada en config/landmarks.csv. {self.estado.text()}")
            return i
        except Exception as e:  # noqa: BLE001
            self.informar(f"DISCO Y FÓVEA · ERROR\n{e}\n\n{traceback.format_exc(limit=2)}")

    def guardar_y_siguiente(self):
        i = self.guardar()
        if i is None:
            return
        t = self._tabla()
        pendientes = [x for x in t.imagen_id if not t.set_index("imagen_id").at[x, "revisado"]]
        if not pendientes:
            self._quitar_capas()
            self.informar("DISCO Y FÓVEA · las 45 imágenes están revisadas. Guardado en config/landmarks.csv.")
            return
        orden = list(t.imagen_id)
        siguiente = next((x for x in orden[orden.index(i) + 1:] if x in pendientes), pendientes[0])
        self.refrescar(seleccionar=siguiente)
        self.cargar(siguiente)
