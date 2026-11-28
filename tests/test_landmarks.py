"""Landmarks: propuesta de fóvea, guardado de revisiones y variantes del preprocesamiento del TP1."""

import numpy as np
import pandas as pd
import pytest

from tp3 import landmarks, preproceso as pp


def test_propuesta_encuentra_la_zona_oscura_hacia_el_centro():
    img = np.full((400, 600), 0.6)
    fov = np.ones_like(img, bool)
    img[180:220, 230:270] = 0.1          # "fóvea" a ~2,5 diámetros a la izquierda del disco
    img[100:120, 520:540] = 0.0          # zona oscura del lado equivocado: no debe elegirse
    f, c = landmarks.proponer_fovea(img, fov, disco_fila=200, disco_col=500, diam=100)
    assert abs(f - 200) < 15 and abs(c - 250) < 15


def test_actualizar_marca_revisada_y_origen(tmp_path):
    ruta = tmp_path / "lm.csv"
    t = pd.DataFrame([dict(imagen_id="01_h", disco_fila=100.0, disco_col=200.0, disco_diam=50.0,
                           fovea_fila=110.0, fovea_col=80.0, origen_disco="expertos",
                           origen_fovea="propuesta automática", revisado=False, nota="")])
    landmarks.guardar(t, ruta)
    landmarks.actualizar("01_h", disco=(100.0, 200.0), fovea=(110.5, 80.0), ruta=ruta)
    r = landmarks.leer(ruta).iloc[0]
    assert r.revisado and r.origen_fovea == "propuesta automática, revisada" and r.origen_disco == "expertos"
    landmarks.actualizar("01_h", fovea=(130.0, 60.0), ruta=ruta)
    assert landmarks.leer(ruta).iloc[0].origen_fovea == "corregida a mano"


@pytest.mark.parametrize("variante", pp.VARIANTES_TP1)
def test_variantes_tp1_normalizadas(variante):
    rng = np.random.default_rng(0)
    # Tamaño realista (la corrección usa σ = 105 px) con un gradiente de iluminación horizontal.
    yy, xx = np.mgrid[0:600, 0:1200]
    img = (0.3 + 0.4 * xx / 1200 + rng.normal(0, 0.02, xx.shape)).astype(np.float32)
    fov = np.ones_like(img, bool)
    out = pp.aplicar_tp1(img, fov, variante)
    assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
    if "fondo" in variante:  # lejos de los bordes, la corrección de fondo aplana el gradiente
        izq, der = (slice(None), slice(300, 400)), (slice(None), slice(800, 900))
        rango_out = out.max() - out.min()
        rango_img = img.max() - img.min()
        assert abs(out[izq].mean() - out[der].mean()) / rango_out < abs(img[izq].mean() - img[der].mean()) / rango_img
