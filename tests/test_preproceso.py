"""Preprocesamiento (Act. 1): submuestreo, normalización, relleno y mediciones de calibre."""

import numpy as np
import pytest

from tp3 import exploracion as ex
from tp3 import preproceso as pp


def test_submuestreo_promedia_por_area():
    img = np.arange(16, dtype=np.float32).reshape(4, 4)
    r = pp.submuestrear_imagen(img, 2)
    assert r.shape == (2, 2)
    assert r[0, 0] == pytest.approx(img[:2, :2].mean())


def test_mascara_por_fraccion_de_area():
    m = np.zeros((4, 4), bool)
    m[0, 0] = m[0, 1] = True  # 2 de 4 px del primer bloque
    assert pp.submuestrear_mascara(m, 2, 0.5)[0, 0]
    assert not pp.submuestrear_mascara(m, 2, 0.75)[0, 0]


def test_normalizacion_usa_solo_el_fov():
    img = np.full((10, 10), 50.0)
    img[5:] = 150.0
    fov = np.zeros((10, 10), bool)
    fov[2:8, 2:8] = True
    img[0, 0] = 1e6  # fuera del FOV: no debe influir
    n, (lo, hi) = pp.normalizar(img, fov, (0, 100))
    assert (lo, hi) == (50.0, 150.0)
    assert n[fov].min() == 0 and n[fov].max() == 1


def test_relleno_copia_el_borde_del_fov():
    img = np.zeros((5, 5), np.float32)
    fov = np.zeros((5, 5), bool)
    fov[1:4, 1:4] = True
    img[fov] = 7
    r = pp.rellenar_fuera_fov(img, fov)
    assert (r == 7).all()


def test_calibre_de_un_vaso_recto():
    gt = np.zeros((40, 60), bool)
    gt[18:23, 5:55] = True  # vaso horizontal de 5 px
    esq, d = ex.calibres(gt)
    assert np.median(d) == pytest.approx(6, abs=1.1)  # 2 × distancia al fondo (convención del TP2)


def test_efecto_submuestreo_pierde_vasos_finos_a_factor_alto():
    gt = np.zeros((120, 120), bool)
    gt[30, 10:110] = True        # vaso de 1 px
    gt[70:80, 10:110] = True     # vaso de 10 px
    fov = np.ones_like(gt)
    esq, d = ex.calibres(gt)
    f1 = ex.efecto_submuestreo(gt, fov, esq, d, 1, 0.5)
    f4 = ex.efecto_submuestreo(gt, fov, esq, d, 4, 0.5)
    assert f1["retencion_<=3"] == 1
    assert f4["retencion_<=3"] < 0.5 and f4["retencion_>8"] == 1


def test_hash_config_cambia_con_los_parametros():
    p = dict(pp.POR_DEFECTO)
    q = dict(p, factor=3)
    assert pp.hash_config(p) != pp.hash_config(q)
