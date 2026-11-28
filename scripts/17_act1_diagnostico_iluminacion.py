"""Act. 1: diagnóstico de iluminación y contraste local que motiva probar el preprocesamiento del TP1.

En el TP1 la retina con iluminación no uniforme (Retina6) se corrigió con corrección de fondo
(gaussiano grande, por resta) y CLAHE. Antes de probar esas correcciones en HRF se mide si HRF
tiene el problema que corrigen, con las mismas medidas en HRF y en las retinas del TP1:

    desnivel de fondo     (fondo en el centro − fondo en la periferia) / rango de la imagen
    rango de fondo        (P95 − P5 del fondo) / rango de la imagen
    contraste periferia/centro   P90 del black-hat (vasos oscuros) en la periferia / en el centro

El fondo es un cierre en escala de grises (borra los vasos, que son oscuros) suavizado con un
gaussiano grande. Centro = r < 0,35 R; periferia = 0,75 R < r < 0,95 R del FOV (el disco óptico
queda entre ambos). Las tres medidas no cambian con ganancia ni offset, así que se pueden comparar
imágenes con normalizaciones distintas. Las escalas se fijan relativas al diámetro del FOV.

Además mide cómo cambian las medidas en HRF con cada variante del TP1 (¿hacen lo que deberían?).

Salidas: resultados/act1/iluminacion.csv, resultados/act1/act1_iluminacion.png.
Uso: pixi run act1-iluminacion                 (~10 min)
     pixi run act1-iluminacion --solo-figura   (rehace la figura desde el CSV)
"""
import _path  # noqa: F401

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage import io, morphology  # noqa: E402

from tp3 import datos, preproceso as pp, rutas  # noqa: E402

SALIDA = rutas.RESULTADOS / "act1"
POOL = {"Retina1": "referencia", "Retina6": "iluminación no uniforme"}


def medidas(img, fov):
    """Desnivel y rango del fondo y contraste vascular periferia/centro, dentro del FOV."""
    img = np.asarray(img, np.float64)
    filas, cols = np.nonzero(fov)
    fc, cc = filas.mean(), cols.mean()
    R = 0.5 * max(np.ptp(filas), np.ptp(cols))
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - fc, xx - cc) / R
    lo, hi = np.percentile(img[fov], [1, 99])
    rango = hi - lo
    radio = max(2, int(round(2 * R / 200)))
    cierre = morphology.closing(img, morphology.disk(radio))
    fondo = ndi.gaussian_filter(cierre, 2 * R / 30)
    blackhat = cierre - img
    adentro = ndi.binary_erosion(fov, iterations=max(1, int(0.03 * R)))
    centro, periferia = adentro & (r < 0.35), adentro & (r > 0.75) & (r < 0.95)
    return dict(
        desnivel_fondo=float((np.median(fondo[centro]) - np.median(fondo[periferia])) / rango),
        rango_fondo=float(np.subtract(*np.percentile(fondo[adentro], [95, 5])) / rango),
        contraste_periferia_centro=float(np.percentile(blackhat[periferia], 90) /
                                         np.percentile(blackhat[centro], 90)),
    )


def fov_pool(img):
    """FOV de una retina del pool: lo que no es el fondo negro, sin huecos."""
    m = ndi.gaussian_filter(img.astype(float), 3) > 0.15 * np.percentile(img, 99)
    return ndi.binary_fill_holes(morphology.binary_opening(m, morphology.disk(5)))


def calcular():
    filas = []
    cfg = pp.leer_config()
    for i in datos.listar_ids():
        r = pp.cargar_preprocesada(i, cfg)
        for variante in pp.VARIANTES_TP1:
            img = r["img"] if variante == pp.VARIANTES_TP1[0] else pp.aplicar_tp1(r["img"], r["fov"], variante)
            filas.append(dict(imagen_id=i, fuente="HRF", grupo=datos.grupo_de(i), variante=variante,
                              **medidas(img, r["fov"])))
    for nombre, desc in POOL.items():
        img = io.imread(rutas.POOL / "originales" / f"{nombre}.png", as_gray=True)[10:549, 10:549]
        filas.append(dict(imagen_id=nombre, fuente="pool TP1", grupo=desc, variante=pp.VARIANTES_TP1[0],
                          **medidas(img, fov_pool(img))))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "iluminacion.csv", index=False)
    return t


# --solo-figura: rehace la figura desde el CSV, sin recalcular.
t = pd.read_csv(SALIDA / "iluminacion.csv") if "--solo-figura" in sys.argv else calcular()

MED = ["desnivel_fondo", "rango_fondo", "contraste_periferia_centro"]
base = t[(t.fuente == "HRF") & (t.variante == pp.VARIANTES_TP1[0])]
print("HRF sin preproceso TP1 (mediana [P10, P90]):")
for m in MED:
    print(f"  {m:28s} {base[m].median():.3f} [{base[m].quantile(.1):.3f}, {base[m].quantile(.9):.3f}]")
print(t[t.fuente == "pool TP1"][["imagen_id"] + MED].round(3).to_string(index=False))
print("\nHRF por variante (mediana):")
print(t[t.fuente == "HRF"].groupby("variante", sort=False)[MED].median().round(3).to_string())

# Figura: distribución en HRF (puntos) contra las retinas del TP1 (líneas).
titulos = {"desnivel_fondo": "Desnivel de fondo centro − periferia\n(/ rango; 0 = parejo)",
           "rango_fondo": "Rango del fondo dentro del FOV\n(/ rango; 0 = parejo)",
           "contraste_periferia_centro": "Contraste vascular periferia / centro\n(1 = parejo)"}
etiquetas = ["sin\npreproceso", "fondo", "CLAHE", "fondo\n+ CLAHE"]
fig, ejes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(wspace=0.35))
rng = np.random.default_rng(0)
for ax, m in zip(ejes, MED):
    for k, v in enumerate(pp.VARIANTES_TP1):
        y = t[(t.fuente == "HRF") & (t.variante == v)][m]
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(y)), y, s=9, color="#2a78d6", alpha=0.6, linewidths=0)
        ax.plot([k - 0.25, k + 0.25], [y.median()] * 2, color="#1d1d1b", lw=2)
    # El contraste vascular depende de cuántos vasos hay en cada zona, que cambia con el encuadre:
    # no es comparable entre HRF y los recortes del TP1, así que ahí no se dibujan las retinas del TP1.
    for (nombre, desc), color in zip(POOL.items() if m != "contraste_periferia_centro" else [],
                                     ("#1baf7a", "#eb6834")):
        val = t[(t.imagen_id == nombre)][m].iloc[0]
        ax.axhline(val, color=color, lw=1.5, ls="--", label=f"{nombre} del TP1 ({desc})")
    ax.set_xticks(range(4), etiquetas, fontsize=8)
    ax.set_title(titulos[m], fontsize=9, loc="left")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
ejes[0].legend(frameon=False, fontsize=7, loc="best")
fig.suptitle("HRF (45 imágenes, azul; línea negra = mediana) contra las retinas del TP1", x=0.125, ha="left",
             fontweight="bold", y=1.04)
fig.savefig(SALIDA / "act1_iluminacion.png", bbox_inches="tight", dpi=150, facecolor="#fcfcfb")
print(f"\n-> {SALIDA / 'iluminacion.csv'}, act1_iluminacion.png")
