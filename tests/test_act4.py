"""Act. 4: ROIs, nombres de descriptores y CV anidada de la clasificación por imagen."""

import numpy as np
import pandas as pd

from tp3 import descriptores_imagen as di, rois as R
from tp3.ml import clasificacion as cl


def test_rois_disjuntas_y_dentro_del_fov():
    fov = np.zeros((300, 400), bool)
    yy, xx = np.indices(fov.shape)
    fov[np.hypot(yy - 150, xx - 200) < 140] = True
    m = R.mascaras(fov, 150, 300, 20, 150, 180)
    partes = [m["peripapilar"], m["macular"], m["periferia"]]
    assert all((p & ~fov).sum() == 0 for p in partes)
    assert sum(p.astype(int) for p in partes).max() == 1          # no se solapan
    disco = fov & (np.hypot(yy - 150, xx - 300) < 20)
    assert not (disco & np.logical_or.reduce(partes)).any()      # el disco queda afuera
    assert (np.logical_or.reduce(partes) | disco).sum() == fov.sum()
    lab = R.etiquetas(m)
    assert set(np.unique(lab)) == {0, 1, 2, 3}


def test_familia_de_columna():
    assert di.familia("vasc_densidad__peripapilar") == ("vascular", "densidad", "peripapilar")
    assert di.familia("tex_gabor_l8_magnitud__fov")[0] == "gabor"
    assert di.familia("tex_glcm_idm__macular")[::2] == ("glcm", "macular")


def _datos(n_por_clase=12, p_ruido=60, semilla=0):
    rng = np.random.default_rng(semilla)
    y = np.repeat(["sano", "glaucoma", "rd"], n_por_clase)
    X = rng.normal(size=(len(y), p_ruido))
    señal = pd.Series(y).map({"sano": 0.0, "glaucoma": 5.0, "rd": 10.0}).values
    X[:, 0] += señal
    X[:, 1] += señal
    cols = [f"tex_x{k}_a__fov" for k in range(p_ruido)]
    return pd.DataFrame(X, columns=cols, index=[f"i{k}" for k in range(len(y))]), pd.Series(y)


def test_cv_anidada_aprende_la_señal_y_el_dummy_no():
    X, y = _datos()
    folds = cl.folds_semilla(y.values, 0)
    pf, preds = cl.cv_externa("svm", X, y, folds)
    assert np.mean([f["accuracy_balanceada"] for f in pf]) > 0.8
    assert len(preds) == len(y) and set(preds.imagen_id) == set(X.index)
    pf_d, _ = cl.cv_externa("dummy", X, y, folds)
    assert np.mean([f["accuracy_balanceada"] for f in pf_d]) < 0.4


def test_seleccion_dentro_del_fold_no_inventa_señal():
    """Con ruido puro, la selección dentro de cada fold deja la accuracy cerca del azar."""
    rng = np.random.default_rng(1)
    X, y = _datos(p_ruido=200, semilla=1)
    X[:] = rng.normal(size=X.shape)
    pf, _ = cl.cv_externa("knn", X, y, cl.folds_semilla(y.values, 3))
    assert np.mean([f["accuracy_balanceada"] for f in pf]) < 0.6


def test_folds_split_cubre_todo_sin_repetir():
    s = {"folds": [["a", "b"], ["c"], ["d", "e"]]}
    folds = cl.folds_split(["e", "d", "c", "b", "a"], s)
    todos = np.concatenate(folds)
    assert sorted(todos) == [0, 1, 2, 3, 4]


def test_quitar_filas_del_registro(tmp_path):
    from tp3 import registro

    ruta = tmp_path / "r.csv"
    cfg = registro.config(tarea="clasificacion", observaciones="Act. 4: conjunto de features x")
    registro.registrar([dict(cfg, imagen_id="a"), dict(cfg, imagen_id="b")], ruta)
    registro.registrar([dict(registro.config(tarea="segmentacion", observaciones="otro"), imagen_id="c")], ruta)
    assert registro.quitar(lambda f: f["observaciones"].startswith("Act. 4"), ruta) == 2
    assert list(registro.leer(ruta).imagen_id) == ["c"]


def test_completar_segmentacion_cuenta_pixeles_evaluados():
    from tp3 import registro

    ims = [dict(imagen_id="a", tp=3, fn=1, fp=2, tn=10), dict(imagen_id="b", tp=1, fn=0, fp=0, tn=5)]
    c = registro.completar_segmentacion(dict(conjunto_evaluado="validacion", umbral=0.5), ims)
    assert c["n_por_clase_val"] == dict(fondo=17, vaso=5)
    assert c["postproceso"] == dict(umbral=0.5, limpieza="ninguna")
    t = registro.completar_segmentacion(dict(conjunto_evaluado="test", postproceso={"x": 1}), ims)
    assert "n_por_clase_test" in t and t["postproceso"] == {"x": 1}
