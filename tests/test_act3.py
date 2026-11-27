"""Act. 3: features, muestreo, selección, evaluación y modelos en casos sintéticos."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from tp3.ml import evaluacion as ev, features, muestreo, seleccion as sel, segmentacion as sg


def _imagen_con_vaso(n=96):
    img = np.full((n, n), 0.7)
    gt = np.zeros((n, n), bool)
    gt[n // 2 - 2:n // 2 + 2, 5:n - 5] = True        # vaso horizontal oscuro de 4 px
    img[gt] = 0.3
    img = ndi.gaussian_filter(img, 0.8) + np.random.default_rng(0).normal(0, 0.01, img.shape)
    return np.clip(img, 0, 1), gt, np.ones((n, n), bool)


def test_stack_tiene_41_mapas_finitos_y_nombres_unicos():
    img, gt, fov = _imagen_con_vaso()
    stack, nombres = features.calcular_stack(img, fov)
    assert stack.shape == (96, 96, 41) and stack.dtype == np.float32
    assert len(set(nombres)) == 41 and np.isfinite(stack).all()


def test_features_distinguen_el_vaso():
    """Frangi y la Hessiana responden más sobre el vaso que en el fondo."""
    img, gt, fov = _imagen_con_vaso()
    stack, nombres = features.calcular_stack(img, fov)
    for n in ("frangi", "hessiana_s2"):
        k = nombres.index(n)
        assert stack[..., k][gt].mean() > stack[..., k][~ndi.binary_dilation(gt, iterations=6)].mean()


def test_muestreo_balanceado_y_anillo():
    _, gt, fov = _imagen_con_vaso(120)
    rng = np.random.default_rng(0)
    idx = muestreo.indices_balanceados(gt, fov, 100, 0.5, (1, 5), rng)
    y = gt.ravel()[idx]
    assert y.sum() == 100 and (~y).sum() == 100
    cerca = ndi.binary_dilation(gt, iterations=5) & ~gt
    assert cerca.ravel()[idx[~y]].sum() == 50          # mitad del fondo en el anillo


def test_dilatar_cero_no_dilata():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    assert muestreo._dilatar(m, 0).sum() == 1          # scipy con iterations=0 llenaría todo


def test_seleccion_correlacion_elimina_duplicadas():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = np.c_[a, a * 2 + 1, rng.normal(size=500)]
    cols, _ = sel.por_correlacion(X, 0.95)
    assert list(cols) == [0, 2]


def test_seleccion_dentro_del_pipeline():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X[:, 3] > 0).astype(int)
    m = sel.con_seleccion([3], sg.construir("rf", n_estimators=20)).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.95


@pytest.mark.parametrize("familia,hiper", [("knn", dict(n_neighbors=5)), ("svm", dict(kernel="rbf", C=1)),
                                           ("rf", dict(n_estimators=20))])
def test_modelos_dan_puntajes_en_0_1(familia, hiper):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = sg.construir(familia, **hiper).fit(X, y)
    p = sg.puntaje(m, X)
    assert p.shape == (300,) and p.min() >= 0 and p.max() <= 1
    assert ((p >= 0.5) == y).mean() > 0.85


def test_evaluar_por_imagen():
    y = np.r_[np.ones(10), np.zeros(90), np.ones(20), np.zeros(80)].astype(bool)
    p = y * 0.8 + 0.1
    g = np.r_[np.full(100, "01_h"), np.full(100, "02_g")]
    u, por_imagen = ev.evaluar(p, y, g)
    assert [m["imagen_id"] for m in por_imagen] == ["01_h", "02_g"]
    assert all(m["dice"] == 1 for m in por_imagen) and 0.1 < u <= 0.9
