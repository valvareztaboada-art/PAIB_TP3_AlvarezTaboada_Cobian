"""Act. 1: figuras a partir de los CSV de resultados/act1/.

    act1_canales.png       CNR vaso/fondo por canal
    act1_calibres.png      distribución del diámetro de los vasos por grupo
    act1_submuestreo.png   conservación del gold standard según el factor
    act1_desbalance.png    proporción de vaso en el FOV por imagen y grupo
    act1_ejemplo.png       la misma zona de vasos finos a cada factor

Uso: pixi run act1-figuras   (después de act1-analisis y preprocesar)
"""
import _path  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tp3 import datos, exploracion as ex, preproceso as pp, rutas  # noqa: E402

R = rutas.RESULTADOS / "act1"
SUPERFICIE, TEXTO, TEXTO_2, GRILLA = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GRUPOS = {"sano": "#2a78d6", "glaucoma": "#eb6834", "rd": "#1baf7a"}  # categóricos 1-3 (validados)
NOMBRE_GRUPO = {"sano": "Sano", "glaucoma": "Glaucoma", "rd": "Retinopatía diabética"}
RAMPA = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal: vasos finos -> gruesos (validada)
AZUL = "#2a78d6"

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


def fig_canales():
    c = pd.read_csv(R / "contraste_canales.csv")
    orden = c.groupby("canal")["cnr"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(6, 2.8))
    rng = np.random.default_rng(0)
    for k, canal in enumerate(orden):
        v = c.loc[c.canal == canal, "cnr"].to_numpy()
        ax.barh(k, v.mean(), height=0.55, color=AZUL if canal == "verde" else "#9ec5f4")
        ax.scatter(v, k + rng.uniform(-0.15, 0.15, len(v)), s=8, color=TEXTO_2, alpha=0.5, zorder=3, linewidths=0)
        ax.text(v.max() + 0.03, k, f"{v.mean():.2f} ± {v.std():.2f}", va="center", color=TEXTO, fontsize=8)
    ax.set_yticks(range(len(orden)), [o.capitalize() for o in orden])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("CNR vaso / fondo local  (μ_fondo − μ_vaso) / σ_fondo")
    ax.set_title("Contraste vascular por canal (45 imágenes; barra = media, puntos = imágenes)")
    ax.set_xlim(left=min(0, c.cnr.min() - 0.05))
    guardar(fig, "act1_canales.png")


def fig_calibres():
    h = pd.read_csv(R / "calibre_histograma.csv")
    centro = (h.diametro_desde_px + h.diametro_hasta_px) / 2
    fig, ax = plt.subplots(figsize=(6, 3))
    for g, color in GRUPOS.items():
        # Distribución acumulada: el diámetro medido toma valores discretos
        # (2·distancia euclídea), y un histograma fino queda lleno de picos.
        ax.step(h.diametro_hasta_px, np.cumsum(h[g]) / h[g].sum() * 100, where="post",
                color=color, label=NOMBRE_GRUPO[g])
    ax.axvline(3, color=TEXTO_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(3.4, 4, "vasos finos ≤ 3 px", color=TEXTO_2, fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Diámetro del vaso sobre el esqueleto (px, resolución nativa)")
    ax.set_ylabel("% del esqueleto con diámetro ≤ x")
    ax.set_title("Calibre de los vasos del gold standard (distribución acumulada)")
    ax.legend(loc="lower right")
    guardar(fig, "act1_calibres.png")


def fig_submuestreo():
    s = pd.read_csv(R / "submuestreo.csv")
    s = s[s.umbral_gt == 0.5]
    m = s.groupby("factor").mean(numeric_only=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3), gridspec_kw=dict(wspace=0.35))
    for k, (e, color) in enumerate(zip(ex.ETIQUETAS_CALIBRE, RAMPA)):
        y = m[f"retencion_{e}"] * 100
        a1.plot(m.index, y, color=color, marker="o", markersize=5, label=f"{e} px")
    a1.set_xticks(m.index, [f"×{f}" for f in m.index])
    a1.set_ylabel("% del esqueleto nativo conservado")
    a1.set_xlabel("Factor de submuestreo")
    a1.set_title("Vasos conservados por calibre")
    a1.legend(title="Calibre nativo", fontsize=8, title_fontsize=8)
    # Mediana: el cociente se dispara en imágenes con pocas componentes nativas.
    med = s.groupby("factor")["componentes_relativos"].median()
    a2.plot(med.index, med, color=AZUL, marker="o", markersize=5)
    for f, v in med.items():
        a2.annotate(f"{v:.1f}×", (f, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    a2.set_xticks(m.index, [f"×{f}" for f in m.index])
    a2.set_ylabel("Componentes conexas / nativas (mediana)")
    a2.set_xlabel("Factor de submuestreo")
    a2.set_title("Fragmentación de la red")
    a2.set_ylim(bottom=0)
    guardar(fig, "act1_submuestreo.png")


def fig_desbalance():
    d = pd.read_csv(R / "desbalance.csv")
    fig, ax = plt.subplots(figsize=(6, 3))
    rng = np.random.default_rng(1)
    for k, (g, color) in enumerate(GRUPOS.items()):
        v = d.loc[d.grupo == g, "fraccion_vaso_fov"].to_numpy() * 100
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=color, edgecolors=SUPERFICIE, linewidths=1.5, zorder=3)
        ax.hlines(v.mean(), k - 0.25, k + 0.25, color=TEXTO, linewidth=2, zorder=4)
        ax.text(k + 0.28, v.mean(), f"{v.mean():.1f} %", va="center", fontsize=8)
    ax.set_xticks(range(3), [NOMBRE_GRUPO[g] for g in GRUPOS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Vaso dentro del FOV (%)")
    ax.set_title("Desbalance vaso / fondo por imagen (línea = media del grupo)")
    guardar(fig, "act1_desbalance.png")


def fig_ejemplo(lado=240):
    """La imagen con más vasos finos y, dentro de ella, la zona con más esqueleto de ≤ 3 px."""
    from scipy import ndimage as ndi

    c = pd.read_csv(R / "calibre_por_imagen.csv")
    id_imagen = c.sort_values("fraccion_<=3", ascending=False).imagen_id.iloc[0]
    rgb, gt, fov = datos.cargar(id_imagen)
    gt &= fov
    esq, diam = ex.calibres(gt)
    finos = np.zeros(gt.shape, np.float32)
    finos[esq] = diam <= 3
    densidad = ndi.uniform_filter(finos, lado)
    densidad[~pp.erosionar_fov(fov, lado)] = 0
    fc, cc = np.unravel_index(np.argmax(densidad), densidad.shape)
    fila, col = (fc - lado // 2) // 12 * 12, (cc - lado // 2) // 12 * 12  # múltiplo de 1..4
    verde = pp.canal(rgb, "verde")
    naranja = np.array([0xEB, 0x68, 0x34, 140]) / 255
    fig, ejes = plt.subplots(1, 4, figsize=(10, 2.9))
    for ax, f in zip(ejes, (1, 2, 3, 4)):
        v = pp.submuestrear_imagen(verde, f)
        g = pp.submuestrear_mascara(gt, f, 0.5)
        f0, c0, n = fila // f, col // f, lado // f
        ax.imshow(v[f0:f0 + n, c0:c0 + n], cmap="gray", interpolation="nearest")
        capa = np.zeros((n, n, 4))
        capa[g[f0:f0 + n, c0:c0 + n]] = naranja
        ax.imshow(capa, interpolation="nearest")
        ax.set_title(f"×{f}  ({v.shape[1]}×{v.shape[0]} px)", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f"{id_imagen} ({datos.grupo_de(id_imagen)}): gold standard (naranja) sobre el canal verde, "
                 f"misma zona de {lado}×{lado} px nativos", x=0.01, ha="left", fontsize=10, fontweight="bold")
    guardar(fig, "act1_ejemplo.png")


print(f"Figuras en {R}:")
fig_canales()
fig_calibres()
fig_submuestreo()
if (R / "desbalance.csv").exists():
    fig_desbalance()
fig_ejemplo()
