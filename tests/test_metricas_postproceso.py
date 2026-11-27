"""Métricas, postproceso, registro y descriptores con casos de resultado conocido."""

import csv

import numpy as np
import pytest

from tp3 import descriptores, metricas as me, postproceso as po, registro


# ------------------------------------------------------------------ métricas

def _caso():
    gt = np.zeros((10, 10), bool)
    gt[:, :2] = True                       # 20 px de vaso
    pred = np.zeros_like(gt)
    pred[:, 1:3] = True                    # 10 TP + 10 FP, 10 FN
    fov = np.ones_like(gt)
    return pred, gt, fov


def test_metricas_a_mano():
    m = me.metricas_segmentacion(*_caso())
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (10, 10, 10, 70)
    assert m["dice"] == pytest.approx(20 / 40)
    assert m["iou"] == pytest.approx(10 / 30)
    assert m["sensibilidad"] == pytest.approx(0.5)
    assert m["especificidad"] == pytest.approx(70 / 80)
    assert m["accuracy"] == pytest.approx(80 / 100)


def test_fuera_del_fov_no_cuenta():
    pred, gt, fov = _caso()
    fov[:, 2:] = False                     # el FP queda fuera
    m = me.metricas_segmentacion(pred, gt, fov)
    assert m["fp"] == 0 and m["n_pixeles_fov"] == 20


def test_todo_fondo_tiene_accuracy_alta_y_dice_cero():
    gt = np.zeros((100, 100), bool)
    gt[:, :10] = True
    m = me.metricas_segmentacion(np.zeros_like(gt), gt, np.ones_like(gt))
    assert m["accuracy"] == pytest.approx(0.9) and m["dice"] == 0


def test_mapa_tp_fp_fn():
    mapa = me.mapa_tp_fp_fn(*_caso())
    assert [int((mapa == k).sum()) for k in (1, 2, 3)] == [10, 10, 10]


def test_entropia_y_margen():
    assert me.entropia(0.5) == pytest.approx(1)
    assert me.entropia(np.array([0.0, 1.0])) == pytest.approx([0, 0], abs=1e-9)
    assert me.margen(np.array([0.5, 0.9])) == pytest.approx([0, 0.8])


def test_umbral_libre_perfecto():
    gt = np.zeros((20, 20), bool)
    gt[:5] = True
    prob = gt * 0.9 + 0.05
    r = me.metricas_umbral_libre(prob, gt, np.ones_like(gt))
    assert r["auc_roc"] == pytest.approx(1) and r["auc_pr"] == pytest.approx(1)


def test_resumir_por_grupo():
    filas = [dict(grupo="sano", dice=0.8), dict(grupo="sano", dice=0.6), dict(grupo="rd", dice=0.5)]
    t = me.resumir(filas, metricas=("dice",)).set_index("grupo")
    assert t.loc["todas", "dice_media"] == pytest.approx(1.9 / 3)
    assert t.loc["sano", "dice_desvio"] == pytest.approx(np.std([0.8, 0.6], ddof=1))


def test_clasificacion_a_mano():
    real = ["sano", "sano", "glaucoma", "glaucoma", "rd", "rd"]
    pred = ["sano", "glaucoma", "glaucoma", "glaucoma", "rd", "sano"]
    m = me.metricas_clasificacion(real, pred)
    assert m["matriz"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["por_clase"]["glaucoma"]["sensibilidad"] == 1
    assert m["por_clase"]["glaucoma"]["precision"] == pytest.approx(2 / 3)
    assert m["por_clase"]["sano"]["especificidad"] == pytest.approx(3 / 4)
    assert m["accuracy_balanceada"] == pytest.approx((0.5 + 1 + 0.5) / 3)
    with pytest.raises(ValueError):
        me.metricas_clasificacion(["sano"], ["otra"])


# ------------------------------------------------------------------ postproceso

def test_curva_umbral_coincide_con_binarizar():
    rng = np.random.default_rng(0)
    gt = rng.random((60, 60)) < 0.15
    prob = np.clip(gt * 0.35 + rng.random(gt.shape) * 0.65, 0, 1)
    fov = np.ones_like(gt)
    curva = po.curva_umbral([prob], [gt], [fov]).set_index("umbral")
    for u in (0.3, 0.5, 0.7):
        directo = me.metricas_segmentacion(prob >= u, gt, fov)["dice"]
        assert curva.loc[round(u, 3), "dice"] == pytest.approx(directo, abs=0.02)


def test_elegir_umbral_no_es_0_5_cuando_la_probabilidad_esta_corrida():
    gt = np.zeros((50, 50), bool)
    gt[:, :10] = True
    prob = np.where(gt, 0.3, 0.1)          # el vaso nunca llega a 0,5
    u, _ = po.elegir_umbral([prob], [gt], [np.ones_like(gt)])
    assert 0.1 < u <= 0.3


def test_limpieza_borra_puntos_y_conserva_vasos():
    m = np.zeros((40, 40), bool)
    m[20, 5:35] = m[21, 5:35] = True       # vaso
    m[5, 5] = True                         # punto aislado
    fov = np.ones_like(m)
    r = po.limpiar(m, fov, min_objeto=5)
    assert not r[5, 5] and r[20, 20]


def test_elegir_limpieza_prefiere_la_mas_simple_ante_empate():
    gt = np.zeros((30, 30), bool)
    gt[10:14, 2:28] = True
    prob = gt.astype(float)                # predicción perfecta: no hace falta limpiar
    p, tabla = po.elegir_limpieza([prob], [gt], [np.ones_like(gt)], 0.5)
    assert (p["apertura"], p["cierre"], p["min_objeto"]) == (0, 0, 0)
    assert len(tabla) == 2 * 2 * 7


# ------------------------------------------------------------------ registro

def test_registro_columnas_id_y_agregados(tmp_path):
    cfg = registro.config(tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel",
                          conjunto_evaluado="val", modelo="RF", hiperparametros=dict(n_estimators=10))
    assert cfg["experimento_id"] == registro.config(tarea="segmentacion", enfoque="ML clasico",
                                                    unidad_muestra="pixel", conjunto_evaluado="val",
                                                    modelo="RF", hiperparametros=dict(n_estimators=10))["experimento_id"]
    otra = registro.config(tarea="segmentacion", enfoque="ML clasico", unidad_muestra="pixel",
                           conjunto_evaluado="test", modelo="RF", hiperparametros=dict(n_estimators=10))
    assert otra["experimento_id"] != cfg["experimento_id"]
    por_imagen = [dict(imagen_id="a", grupo="sano", dice=0.8, tp=5),
                  dict(imagen_id="b", grupo="sano", dice=0.6, tp=3),
                  dict(imagen_id="c", grupo="rd", dice=0.4, tp=1)]
    filas = registro.filas_segmentacion(cfg, por_imagen)
    ruta = tmp_path / "r.csv"
    registro.registrar(filas, ruta)
    registro.registrar(registro.filas_segmentacion(otra, por_imagen[:1]), ruta)   # otro experimento: acumula
    with open(ruta, encoding="utf-8-sig") as fh:
        leidas = list(csv.DictReader(fh))
    assert list(leidas[0].keys()) == registro.COLUMNAS
    assert len(leidas) == (3 + 3) + (1 + 2)                   # 3 imágenes + todos/rd/sano; 1 imagen + todos/sano
    agg = [f for f in leidas if f["imagen_id"] == "AGREGADO" and f["grupo"] == "todos"
           and f["experimento_id"] == cfg["experimento_id"]][0]
    assert float(agg["dice"]) == pytest.approx(0.6) and float(agg["dice_desvio"]) == pytest.approx(0.2)
    assert agg["hash_split"] and agg["hash_preproceso"] and agg["hardware"]


def test_registro_rechaza_columnas_mal_escritas(tmp_path):
    with pytest.raises(ValueError):
        registro.registrar([dict(learnin_rate=0.1)], tmp_path / "r.csv")


def test_filas_clasificacion():
    m = me.metricas_clasificacion(["sano", "rd"], ["sano", "sano"])
    filas = registro.filas_clasificacion(registro.config(tarea="clasificacion"), m)
    assert filas[-1]["imagen_id"] == "AGREGADO" and filas[-1]["accuracy"] == 0.5


# ------------------------------------------------------------------ descriptores

def test_descriptores_de_una_y():
    m = np.zeros((80, 80), bool)
    m[40, 5:40] = True                     # tronco
    for k in range(35):                    # dos ramas en diagonal
        m[40 - k, 40 + k] = m[40 + k, 40 + k] = True
    m = np.asarray(m)
    from scipy import ndimage as ndi
    m = ndi.binary_dilation(m)             # vaso de ~3 px
    d = descriptores.descriptores_vasculares(m, np.ones_like(m))
    assert d["n_bifurcaciones"] >= 1 and d["n_extremos"] >= 3
    assert 1.0 <= d["tortuosidad_mediana"] < 1.2


def test_comparar_estructura_identica():
    m = np.zeros((40, 40), bool)
    m[18:21, 3:37] = True
    c = descriptores.comparar_estructura(m, m, np.ones_like(m))
    assert c["longitud_esqueleto_px_dif"] == 0 and c["longitud_esqueleto_px_err_rel"] == 0


def test_registro_reemplaza_el_mismo_experimento(tmp_path):
    cfg = registro.config(tarea="segmentacion", modelo="X", conjunto_evaluado="val")
    ruta = tmp_path / "r.csv"
    registro.registrar(registro.filas_segmentacion(cfg, [dict(imagen_id="a", grupo="sano", dice=0.5)]), ruta)
    otro = registro.config(tarea="segmentacion", modelo="Y", conjunto_evaluado="val")
    registro.registrar(registro.filas_segmentacion(otro, [dict(imagen_id="a", grupo="sano", dice=0.7)]), ruta)
    registro.registrar(registro.filas_segmentacion(cfg, [dict(imagen_id="a", grupo="sano", dice=0.6)]), ruta)
    with open(ruta, encoding="utf-8-sig") as fh:
        filas = list(csv.DictReader(fh))
    x = [f for f in filas if f["modelo"] == "X" and f["imagen_id"] == "a"]
    assert len(x) == 1 and float(x[0]["dice"]) == 0.6                # reemplazado, no duplicado
    assert any(f["modelo"] == "Y" for f in filas)                     # los demás se conservan
