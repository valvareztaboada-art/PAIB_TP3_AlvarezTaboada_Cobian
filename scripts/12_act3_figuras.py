"""Act. 3: figuras a partir de resultados/act3/*.csv y de los mapas de validación.

    act3_grilla.png         AUC-PR de cada configuración y costo de predicción
    act3_validacion.png     Dice por imagen de validación de cada modelo (y Frangi)
    act3_umbral.png         Dice medio en validación según el umbral
    act3_seleccion.png      selección de features y PCA
    act3_importancias.png   importancia por familia de features y top 12
    act3_anotacion.png      Dice según la cantidad de píxeles anotados
    act3_leakage.png        split por imagen vs píxeles mezclados
    act3_ejemplo.png        probabilidad, máscara y TP/FP/FN de cada modelo en una imagen de validación
    act3_feature_maps.png   11 de los 41 feature maps en una zona de una imagen de validación
    act3_trazos.png         trazos pintados en napari (cuando existen)

Uso: pixi run act3-figuras
"""
import _path  # noqa: F401

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tp3 import metricas as me, postproceso as po, preproceso as pp, registro, rutas, splits  # noqa: E402
from tp3.ml import features, muestreo  # noqa: E402

R = rutas.RESULTADOS / "act3"
SUPERFICIE, TEXTO, TEXTO_2, GRILLA = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Categóricos en orden fijo (validados): una entidad = un color en todas las figuras.
COLOR = {"knn": "#2a78d6", "svm": "#eb6834", "rf": "#1baf7a", "frangi": "#eda100"}
NOMBRE = {"knn": "k-NN", "svm": "SVM", "rf": "Random Forest", "frangi": "Frangi (sin aprendizaje)"}

plt.rcParams.update({
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
    "axes.edgecolor": GRILLA, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "text.color": TEXTO, "axes.titlecolor": TEXTO, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150,
})


def guardar(fig, nombre):
    fig.savefig(R / nombre, bbox_inches="tight")
    plt.close(fig)
    print(f"  {nombre}")


def fig_grilla():
    g = pd.read_csv(R / "grilla_hiperparametros.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw=dict(wspace=0.35))
    for k, fam in enumerate(("knn", "svm", "rf")):
        d = g[g.familia == fam]
        x = np.full(len(d), k) + np.linspace(-0.25, 0.25, len(d))
        a1.scatter(x, d.auc_pr, s=22, color=COLOR[fam], edgecolors=SUPERFICIE, linewidths=1.2, zorder=3)
        mejor = d.loc[d.auc_pr.idxmax()]
        a1.annotate(f"{mejor.auc_pr:.3f}", (x[d.index.get_loc(mejor.name)], mejor.auc_pr),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        a2.scatter(np.full(len(d), k) + np.linspace(-0.25, 0.25, len(d)), d.t_prediccion_s_por_millon_px,
                   s=22, color=COLOR[fam], edgecolors=SUPERFICIE, linewidths=1.2, zorder=3)
    for a in (a1, a2):
        a.set_xticks(range(3), [NOMBRE[f] for f in ("knn", "svm", "rf")])
        a.grid(axis="x", visible=False)
    a1.set_ylabel("AUC-PR (muestra natural de validación)")
    a1.set_title("Cada punto = una configuración de la grilla")
    a2.set_yscale("log")
    a2.set_ylabel("Segundos por millón de píxeles (log)")
    a2.set_title("Costo de predicción")
    guardar(fig, "act3_grilla.png")


def fig_validacion():
    d = registro.leer()
    d = d[(d.conjunto_evaluado == "val") & (d.imagen_id != "AGREGADO")]
    # Los modelos vigentes son los de mejores_modelos.csv; de Frangi, la corrida más reciente.
    ids = set(pd.read_csv(R / "mejores_modelos.csv").experimento_id)
    fr = d[d.modelo.str.startswith("Frangi", na=False)]
    if not fr.empty:
        ids.add(fr.sort_values("fecha").experimento_id.iloc[-1])
    d = d[d.experimento_id.isin(ids)].drop_duplicates(["experimento_id", "imagen_id"], keep="last")
    orden = [("frangi", "Frangi"), ("knn", "k-NN"), ("svm", "SVM"), ("rf", "Random Forest")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, (fam, nombre) in enumerate(orden):
        v = d[d.modelo.str.startswith(nombre)]
        v = v[v.enfoque != "no supervisado"]
        if v.empty:
            continue
        ax.scatter(np.full(len(v), k), v.dice, s=24, color=COLOR[fam], edgecolors=SUPERFICIE, linewidths=1.2, zorder=3)
        ax.hlines(v.dice.mean(), k - 0.25, k + 0.25, color=TEXTO, linewidth=2, zorder=4)
        ax.text(k + 0.28, v.dice.mean(), f"{v.dice.mean():.3f}", va="center", fontsize=8)
    ax.set_xticks(range(len(orden)), [NOMBRE[f] for f, _ in orden])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Dice por imagen")
    ax.set_title("Validación: 8 imágenes completas (línea = media)")
    guardar(fig, "act3_validacion.png")


def fig_umbral():
    fig, ax = plt.subplots(figsize=(6, 3))
    for fam in ("knn", "svm", "rf"):
        f = R / f"curva_umbral_{fam}.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        ax.plot(c.umbral, c.dice, color=COLOR[fam], label=NOMBRE[fam])
        m = c.loc[c.dice.idxmax()]
        ax.scatter([m.umbral], [m.dice], color=COLOR[fam], s=36, edgecolors=SUPERFICIE, linewidths=1.5, zorder=4)
        ax.annotate(f"{m.umbral:.2f}", (m.umbral, m.dice), textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.axvline(0.5, color=TEXTO_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.51, 0.02, "0,5", color=TEXTO_2, fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_xlabel("Umbral sobre la probabilidad de vaso")
    ax.set_ylabel("Dice medio (validación)")
    ax.set_title("El umbral óptimo no es 0,5 (muestreo balanceado)")
    ax.set_ylim(bottom=0)
    ax.legend()
    guardar(fig, "act3_umbral.png")


def fig_seleccion():
    s = pd.read_csv(R / "seleccion_features.csv")
    variantes = ["completo", "varianza", "correlacion", "importancia", "permutacion", "pca"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for fam, dx in (("rf", -0.12), ("knn", 0.12)):
        d = s[s.familia == fam].set_index("variante").reindex(variantes)
        ax.scatter(np.arange(len(variantes)) + dx, d.auc_pr, s=30, color=COLOR[fam], label=NOMBRE[fam],
                   edgecolors=SUPERFICIE, linewidths=1.2, zorder=3)
    etiquetas = []
    rf = s[s.familia == "rf"].set_index("variante")
    for v in variantes:
        n = rf.loc[v, "n_componentes_pca"] if v == "pca" else rf.loc[v, "n_features"]
        etiquetas.append(f"{v}\n({int(n)} {'comp.' if v == 'pca' else 'feat.'})")
    ax.set_xticks(range(len(variantes)), etiquetas)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("AUC-PR (validación)")
    ax.set_title("Selección de features y PCA (ajustados en train)")
    ax.legend()
    guardar(fig, "act3_seleccion.png")


def fig_importancias():
    imp = pd.read_csv(R / "importancias.csv")
    fam = imp.groupby("familia")["importancia_impureza_train"].sum().sort_values()
    top = imp.sort_values("importancia_impureza_train", ascending=False).head(12).iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw=dict(wspace=0.6))
    a1.barh(range(len(fam)), fam.values, color="#2a78d6", height=0.6)
    a1.set_yticks(range(len(fam)), fam.index)
    a1.set_xlabel("Importancia por impureza (suma por familia)")
    a1.set_title("Random Forest: qué familias usa")
    a1.grid(axis="y", visible=False)
    a2.barh(range(len(top)), top.importancia_impureza_train, color="#2a78d6", height=0.6)
    a2.set_yticks(range(len(top)), top.feature)
    a2.set_xlabel("Importancia por impureza")
    a2.set_title("Las 12 features más importantes")
    a2.grid(axis="y", visible=False)
    guardar(fig, "act3_importancias.png")


def fig_anotacion():
    c = pd.read_csv(R / "curva_anotacion.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for esc, color in (("28 imágenes", "#1baf7a"), ("3 imágenes", "#2a78d6")):
        d = c[c.escenario == esc].groupby("px_total").dice.agg(["mean", "std"])
        ax.plot(d.index, d["mean"], color=color, marker="o", markersize=5, label=esc)
        ax.fill_between(d.index, d["mean"] - d["std"], d["mean"] + d["std"], color=color, alpha=0.15, linewidth=0)
    # Random Forest entrenado con trazos: eje x = píxeles pintados (no la submuestra usada).
    tr = registro.leer()
    tr = tr[(tr.imagen_id == "AGREGADO") & (tr.grupo == "todos") & (tr.modelo == "Random Forest")
            & tr.observaciones.str.contains("trazos pintados", na=False)]
    for patron, estilo in (("trazos_primer_intento/", dict(marker="X", s=90, color="#52514e",
                                                           label="trazos gruesos (1.er intento)")),
                           ("resultados/act3/trazos/", dict(marker="*", s=160, color="#eb6834",
                                                            label="trazos en napari"))):
        d = tr[tr.observaciones.str.contains(patron, regex=False)]
        if d.empty:
            continue
        fila = d.sort_values("fecha").iloc[-1]
        conteo = json.loads(fila.observaciones.split("imágenes de train (")[1].split("); submuestra")[0].replace("'", '"'))
        n = sum(v["vaso"] + v["fondo"] for v in conteo.values())
        ax.scatter([n], [fila.dice], zorder=5, **estilo)
    ax.set_xscale("log")
    ax.set_xlabel("Píxeles anotados en total (log)")
    ax.set_ylabel("Dice medio (validación, muestra natural)")
    ax.set_title("¿Cuánta anotación necesita el Random Forest?")
    ax.legend()
    guardar(fig, "act3_anotacion.png")


def fig_leakage():
    lk = pd.read_csv(R / "leakage.csv").set_index("separacion")
    vec = R / "leakage_vecinos.csv"
    fig, ejes = plt.subplots(1, 2 if vec.exists() else 1, figsize=(10, 3.4), gridspec_kw=dict(wspace=0.3),
                             squeeze=False)
    a1 = ejes[0, 0]
    colores = {"por imagen": "#2a78d6", "mezclado": "#eb6834", "mezclado (vecinos)": "#eb6834"}
    for k, sep in enumerate(("por imagen", "mezclado")):
        v = lk.loc[sep, "dice"]
        a1.bar(k, v, width=0.55, color=colores[sep])
        a1.text(k, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    a1.set_xticks([0, 1], ["por imagen", "mezclado"])
    a1.set_ylim(0.7, 1.0)
    a1.grid(axis="x", visible=False)
    a1.set_ylabel("Dice")
    a1.set_title("Píxeles dispersos (RF elegido): sin diferencia")
    if vec.exists():
        v = pd.read_csv(vec)
        a2 = ejes[0, 1]
        modelos = list(dict.fromkeys(v.modelo))
        for j, sep in enumerate(("por imagen", "mezclado (vecinos)")):
            d = v[v.separacion == sep].set_index("modelo").reindex(modelos)
            x = np.arange(len(modelos)) + (j - 0.5) * 0.36
            a2.bar(x, d.dice, width=0.34, color=colores[sep], label=sep)
            for xi, vi in zip(x, d.dice):
                a2.text(xi, vi + 0.004, f"{vi:.3f}", ha="center", fontsize=7.5)
        cortas = {"Random Forest (hojas >= 5, el elegido)": "RF elegido\n(hojas ≥ 5)",
                  "Random Forest que memoriza (hojas de 1)": "RF que memoriza\n(hojas de 1)",
                  "k-NN, k = 1": "k-NN\n(k = 1)"}
        etiquetas = [cortas.get(m, m) for m in modelos]
        a2.set_xticks(range(len(modelos)), etiquetas, fontsize=8)
        a2.set_ylim(0.7, 1.0)
        a2.grid(axis="x", visible=False)
        a2.set_title("Bloques de píxeles vecinos: mezclar infla el resultado")
        a2.legend(loc="upper left", fontsize=8)
    guardar(fig, "act3_leakage.png")


def fig_ejemplo():
    cfg = pp.leer_config()
    val = splits.leer_split()["segmentacion"]["val"]
    mb = pd.read_csv(R / "mejores_modelos.csv").set_index("familia")
    carpeta = muestreo.carpeta(cfg["parametros"]) / "mapas"
    i = val[0]
    r = pp.cargar_preprocesada(i, cfg)
    f0, c0, n = 350, 700, 420
    sl = (slice(f0, f0 + n), slice(c0, c0 + n))
    fams = [f for f in ("knn", "svm", "rf") if (carpeta / f / f"{i}.npy").exists()]
    fig, ejes = plt.subplots(len(fams), 3, figsize=(8, 2.7 * len(fams)))
    colores = {1: (0x1b / 255, 0xaf / 255, 0x7a / 255), 2: (0xeb / 255, 0x68 / 255, 0x34 / 255),
               3: (0x2a / 255, 0x78 / 255, 0xd6 / 255)}
    for fila, fam in zip(np.atleast_2d(ejes), fams):
        prob = np.load(carpeta / fam / f"{i}.npy").astype(np.float32)
        m = mb.loc[fam]
        mask = po.postprocesar(prob, r["fov"], m.umbral, m.apertura, m.cierre, m.min_objeto)
        tpfn = me.mapa_tp_fp_fn(mask, r["gt"], r["fov"])
        fila[0].imshow(prob[sl], cmap="magma", vmin=0, vmax=1)
        fila[1].imshow(r["img"][sl], cmap="gray")
        capa = np.zeros((n, n, 4))
        for k, c in colores.items():
            capa[tpfn[sl] == k] = (*c, 0.85)
        fila[1].imshow(capa)
        fila[2].imshow(me.entropia(prob)[sl], cmap="inferno", vmin=0, vmax=1)
        d = me.metricas_segmentacion(mask, r["gt"], r["fov"])["dice"]
        fila[0].set_ylabel(f"{NOMBRE[fam]}\nDice {d:.3f}", fontsize=9)
        for a in fila:
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
    np.atleast_2d(ejes)[0, 0].set_title("Probabilidad de vaso", fontsize=9)
    np.atleast_2d(ejes)[0, 1].set_title("TP verde · FP naranja · FN azul", fontsize=9)
    np.atleast_2d(ejes)[0, 2].set_title("Entropía (incertidumbre)", fontsize=9)
    fig.suptitle(f"Validación {i}: zona de {n}×{n} px", x=0.01, ha="left", fontsize=10, fontweight="bold")
    guardar(fig, "act3_ejemplo.png")


def fig_feature_maps(i="04_g", f0=380, c0=760, n=300):
    """Once feature maps representativos en una zona de una imagen de validación."""
    cfg = pp.leer_config()
    r = pp.cargar_preprocesada(i, cfg)
    stack, nombres = features.calcular_stack(r["img"], r["fov"])
    sl = (slice(f0, f0 + n), slice(c0, c0 + n))
    elegidos = ["intensidad", "gauss_s4", "gradiente_s2", "log_s2", "dog_s4", "gabor_l8_a0", "gabor_l8_max",
                "hessiana_s2", "frangi", "lbp_p8_r1", "desvio_w5"]
    fig, ejes = plt.subplots(2, 6, figsize=(12, 4.6))
    ejes = ejes.ravel()
    ejes[0].imshow(r["img"][sl], cmap="gray")
    capa = np.zeros((n, n, 4))
    capa[r["gt"][sl]] = (0xEB / 255, 0x68 / 255, 0x34 / 255, 0.6)
    ejes[0].imshow(capa)
    ejes[0].set_title("verde + gold standard", fontsize=8)
    for ax, nombre in zip(ejes[1:], elegidos):
        m = stack[..., nombres.index(nombre)][sl]
        lo, hi = np.percentile(m, [1, 99])
        ax.imshow(m, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(nombre, fontsize=8)
    for ax in ejes:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.suptitle(f"Feature maps (validación {i}, zona de {n}×{n} px; 11 de los 41)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    guardar(fig, "act3_feature_maps.png")


def fig_trazos():
    """Trazos pintados en napari (naranja = vaso, azul = fondo) sobre cada imagen."""
    from PIL import Image
    from scipy import ndimage as ndi

    archivos = sorted((R / "trazos").glob("*.png"))
    cfg = pp.leer_config()
    fig, ejes = plt.subplots(1, len(archivos), figsize=(4.2 * len(archivos), 3.2), squeeze=False)
    for ax, a in zip(ejes[0], archivos):
        i = a.stem
        r = pp.cargar_preprocesada(i, cfg)
        lab = np.asarray(Image.open(a))
        ax.imshow(r["img"], cmap="gray")
        capa = np.zeros(lab.shape + (4,))
        # Dilatados sólo para que se vean a esta escala.
        capa[ndi.binary_dilation(lab == 1, iterations=3)] = (0xEB / 255, 0x68 / 255, 0x34 / 255, 1)
        capa[ndi.binary_dilation(lab == 2, iterations=3)] = (0x2A / 255, 0x78 / 255, 0xD6 / 255, 1)
        ax.imshow(capa)
        ax.set_title(f"{i}: {(lab == 1).sum()} px vaso, {(lab == 2).sum()} px fondo", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.suptitle("Trazos pintados en napari (naranja = vaso, azul = fondo; dibujados más gruesos para verlos)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    guardar(fig, "act3_trazos.png")


def mascaras_validacion(fam="rf"):
    """Máscara final, TP/FP/FN y probabilidad del mejor modelo en las 8 imágenes de validación."""
    from tp3.ui.ml_seg import guardar_resultado

    cfg = pp.leer_config()
    m = pd.read_csv(R / "mejores_modelos.csv").set_index("familia").loc[fam]
    params = po.parametros(m.umbral, m.apertura, m.cierre, m.min_objeto)
    carpeta = muestreo.carpeta(cfg["parametros"]) / "mapas" / fam
    for i in splits.leer_split()["segmentacion"]["val"]:
        r = pp.cargar_preprocesada(i, cfg)
        prob = np.load(carpeta / f"{i}.npy").astype(np.float32)
        mask = po.postprocesar(prob, r["fov"], **params)
        guardar_resultado(dict(imagen=i, nombre_modelo=f"ml_seg_{fam}", etiqueta=m.modelo, img=r["img"], fov=r["fov"],
                               prob=prob, mascara=mask, tpfpfn=me.mapa_tp_fp_fn(mask, r["gt"], r["fov"]),
                               metricas=me.metricas_segmentacion(mask, r["gt"], r["fov"]), postproceso=params))
    print(f"  mascaras/ (máscara final, TP/FP/FN y probabilidad de {m.modelo} en las 8 imágenes de validación)")


print(f"Figuras en {R}:")
for nombre, f, requiere in [
    ("grilla", fig_grilla, "grilla_hiperparametros.csv"), ("validación", fig_validacion, "mejores_modelos.csv"),
    ("umbral", fig_umbral, "mejores_modelos.csv"), ("selección", fig_seleccion, "seleccion_features.csv"),
    ("importancias", fig_importancias, "importancias.csv"), ("anotación", fig_anotacion, "curva_anotacion.csv"),
    ("leakage", fig_leakage, "leakage.csv"), ("ejemplo", fig_ejemplo, "mejores_modelos.csv"),
    ("feature maps", fig_feature_maps, "mejores_modelos.csv"), ("trazos", fig_trazos, "trazos"),
]:
    if (R / requiere).exists():
        f()
    else:
        print(f"  (sin {requiere}: se omite {nombre})")
if (R / "mejores_modelos.csv").exists():
    mascaras_validacion("rf")
