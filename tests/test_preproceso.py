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


hrf = pytest.mark.skipif(not pp.rutas.HRF_IMAGENES.exists(), reason="HRF no descargada")


@hrf
def test_cache_se_genera_sola_y_se_invalida_al_cambiar_config(tmp_path, monkeypatch):
    """Una imagen que falta se genera al pedirla; otra configuración no reutiliza la caché."""
    monkeypatch.setattr(pp.rutas, "PROCESADO", tmp_path)
    cfg = {"parametros": dict(pp.POR_DEFECTO, factor=4)}  # chica y rápida
    assert not pp.en_cache("01_h", cfg["parametros"])
    r = pp.cargar_preprocesada("01_h", cfg)
    assert pp.en_cache("01_h", cfg["parametros"])
    assert r["img"].shape == (584, 876) and r["img"].dtype == np.float32
    leida = pp.cargar_preprocesada("01_h", cfg, generar=False)
    assert np.array_equal(leida["img"], r["img"]) and np.array_equal(leida["gt"], r["gt"])
    otra = {"parametros": dict(cfg["parametros"], percentiles=[2.0, 98.0])}
    assert not pp.en_cache("01_h", otra["parametros"])
    with pytest.raises(FileNotFoundError):
        pp.cargar_preprocesada("01_h", otra, generar=False)


def test_descarga_no_repite_si_el_archivo_es_valido(tmp_path, monkeypatch):
    """Si el archivo local ya tiene el hash esperado, no se vuelve a descargar."""
    from tp3 import descarga

    f = tmp_path / "x.bin"
    f.write_bytes(b"no es la base")
    monkeypatch.setitem(descarga.ARCHIVOS, "x.bin", (descarga.sha256(f), None))
    assert descarga.descargar("x.bin", f) == f  # válido: no descarga
