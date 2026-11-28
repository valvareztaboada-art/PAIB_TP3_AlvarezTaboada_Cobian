"""Act. 4, paso 2: descriptores por imagen (vasculares desde gold standard y predichos, y textura).

Para las 45 imágenes calcula, por ROI (fov, peripapilar, macular, periferia; tp3.rois):
  - descriptores vasculares desde el gold standard (version = gt) y desde la máscara predicha
    fuera de fold (version = pred; requiere `pixi run act4-mascaras`);
  - descriptores de textura sobre la imagen preprocesada.

Compara cada descriptor vascular GT vs predicho (sólo en las 36 imágenes de desarrollo; el test
queda para la Act. 7): correlación, sesgo y diferencias entre grupos en cada versión.

Salidas en resultados/act4/: descriptores_textura.csv, descriptores_vasculares.csv,
comparacion_gt_pred.csv, act4_rois.png, act4_gt_vs_pred.png.
Uso: pixi run act4-descriptores   (~5 min)
"""
import _path  # noqa: F401

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402

from tp3 import datos, descriptores_imagen as di, landmarks, preproceso as pp, rois as R, rutas, splits  # noqa: E402
from tp3.ml import mascaras_oof as oof  # noqa: E402

SALIDA = rutas.RESULTADOS / "act4"
SALIDA.mkdir(parents=True, exist_ok=True)
COLORES = {"sano": "#1baf7a", "glaucoma": "#2a78d6", "rd": "#eb6834"}
NOMBRE_GRUPO = {"sano": "sano", "glaucoma": "glaucoma", "rd": "RD"}


def una_imagen(i, tabla_lm, s):
    cfg = pp.leer_config()
    r = pp.cargar_preprocesada(i, cfg)
    m = R.rois_imagen(i, r["fov"], tabla=tabla_lm)
    base = dict(imagen_id=i, grupo=datos.grupo_de(i), conjunto="test" if i in s["test"] else "desarrollo",
                fold=splits.fold_de(i, s))
    tex = dict(base, **di.textura(r["img"], m))
    vas = [dict(base, version="gt", **di.vasculares(r["gt"], m)),
           dict(base, version="pred", **di.vasculares(oof.cargar_mascara(i), m))]
    return tex, vas


def comparar(vasc):
    """Por descriptor (36 imágenes de desarrollo): acuerdo GT-pred y diferencia entre grupos en cada versión."""
    dev = vasc[vasc.conjunto == "desarrollo"]
    gt = dev[dev.version == "gt"].set_index("imagen_id").sort_index()
    pr = dev[dev.version == "pred"].set_index("imagen_id").sort_index()
    filas = []
    for c in [c for c in vasc.columns if c.startswith("vasc_")]:
        a, b = gt[c].astype(float), pr[c].astype(float)
        ok = a.notna() & b.notna()
        fila = dict(descriptor=c, medida=di.familia(c)[1], roi=di.familia(c)[2],
                    pearson=stats.pearsonr(a[ok], b[ok])[0], spearman=stats.spearmanr(a[ok], b[ok])[0],
                    media_gt=a.mean(), media_pred=b.mean(), sesgo_relativo=(b - a)[ok].mean() / a[ok].mean())
        for nombre, v in (("gt", gt), ("pred", pr)):
            grupos = [v[v.grupo == g][c].dropna().astype(float) for g in datos.CLASES]
            fila[f"kruskal_p_{nombre}"] = stats.kruskal(*grupos).pvalue
            for g, x in zip(datos.CLASES, grupos):
                fila[f"mediana_{g}_{nombre}"] = x.median()
        filas.append(fila)
    return pd.DataFrame(filas)


def figura_rois(tabla_lm, s):
    ejemplos = ["05_h", "05_g", "05_dr"]
    fig, ejes = plt.subplots(1, 3, figsize=(13, 3.3))
    colores = np.array([[0, 0, 0, 0], [0.92, 0.41, 0.2, 0.45], [0.12, 0.78, 0.83, 0.45], [0.6, 0.6, 0.6, 0.18]])
    for ax, i in zip(ejes, ejemplos):
        r = pp.cargar_preprocesada(i)
        lab = R.etiquetas(R.rois_imagen(i, r["fov"], tabla=tabla_lm))
        ax.imshow(r["img"], cmap="gray")
        ax.imshow(colores[lab])
        df, dc, rad, ff, fc = R.geometria(i, tabla=tabla_lm)
        ax.plot([dc, fc], [df, ff], "o", color="white", ms=3)
        ax.set_title(f"{i} ({NOMBRE_GRUPO[datos.grupo_de(i)]})", fontsize=9, loc="left")
        ax.axis("off")
    from matplotlib.patches import Patch
    ejes[0].legend(handles=[Patch(color=colores[k][:3], label=n) for n, k in R.ETIQUETAS.items()],
                   loc="lower left", fontsize=7, frameon=True)
    fig.suptitle("ROIs: anillo peripapilar (1-2 radios de disco), mácula (1 diámetro de disco alrededor de la "
                 "fóvea) y periferia", x=0.125, ha="left", fontweight="bold", fontsize=10)
    fig.savefig(SALIDA / "act4_rois.png", bbox_inches="tight", dpi=130, facecolor="#fcfcfb")


def figura_gt_pred(vasc, comp):
    dev = vasc[vasc.conjunto == "desarrollo"]
    medidas = list(di.VASCULARES)
    unidades = {"densidad": "fracción del FOV", "longitud": "px / 100 000 px", "bifurcaciones": "/ 100 000 px",
                "extremos": "/ 100 000 px", "calibre": "px", "tortuosidad": "largo / cuerda"}
    fig, ejes = plt.subplots(2, 3, figsize=(12, 7), gridspec_kw=dict(hspace=0.45, wspace=0.3))
    for ax, med in zip(ejes.flat, medidas):
        c = f"vasc_{med}__fov"
        g = dev[dev.version == "gt"].set_index("imagen_id")
        p = dev[dev.version == "pred"].set_index("imagen_id").loc[g.index]
        for grupo, color in COLORES.items():
            sel = g.grupo == grupo
            ax.scatter(g.loc[sel, c], p.loc[sel, c], s=18, color=color, label=NOMBRE_GRUPO[grupo],
                       edgecolors="white", linewidths=0.5)
        lo = np.nanmin([g[c].min(), p[c].min()])
        hi = np.nanmax([g[c].max(), p[c].max()])
        ax.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--")
        fila = comp.set_index("descriptor").loc[c]
        ax.set_title(f"{med} ({unidades[med]})\nSpearman {fila.spearman:.2f} · sesgo {fila.sesgo_relativo:+.0%}",
                     fontsize=9, loc="left")
        ax.set_xlabel("desde el gold standard", fontsize=8)
        ax.set_ylabel("desde la máscara predicha", fontsize=8)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    ejes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Descriptores vasculares globales: gold standard vs segmentación predicha fuera de fold "
                 "(36 imágenes de desarrollo)", x=0.125, ha="left", fontweight="bold", fontsize=10)
    fig.savefig(SALIDA / "act4_gt_vs_pred.png", bbox_inches="tight", dpi=130, facecolor="#fcfcfb")


if __name__ == "__main__":
    t0 = time.time()
    s = splits.leer_split()
    tabla_lm = landmarks.leer()
    if not tabla_lm.revisado.all():
        print(f"AVISO: {int((~tabla_lm.revisado).sum())} imágenes con disco/fóvea sin revisar.")
    ids = datos.listar_ids()
    res = Parallel(n_jobs=4)(delayed(una_imagen)(i, tabla_lm, s) for i in ids)
    tex = pd.DataFrame([r[0] for r in res])
    vasc = pd.DataFrame([v for r in res for v in r[1]])
    tex.to_csv(SALIDA / "descriptores_textura.csv", index=False)
    vasc.to_csv(SALIDA / "descriptores_vasculares.csv", index=False)
    comp = comparar(vasc)
    comp.to_csv(SALIDA / "comparacion_gt_pred.csv", index=False)
    figura_rois(tabla_lm, s)
    figura_gt_pred(vasc, comp)
    pd.set_option("display.width", 200)
    print(comp[comp.roi == "fov"][["medida", "spearman", "sesgo_relativo", "kruskal_p_gt", "kruskal_p_pred",
                                   "mediana_sano_gt", "mediana_glaucoma_gt", "mediana_rd_gt",
                                   "mediana_sano_pred", "mediana_glaucoma_pred", "mediana_rd_pred"]].round(3)
          .to_string(index=False))
    print(f"\n{tex.shape[1] - 4} descriptores de textura, {vasc.shape[1] - 5} vasculares por versión. "
          f"-> {SALIDA}  ({time.time() - t0:.0f} s)")
