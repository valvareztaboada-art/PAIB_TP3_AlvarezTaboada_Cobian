"""Act. 2: genera config/splits.json (semilla 42), lo valida y lo documenta.

Escribe:
    config/splits.json                   la división que usan todos los scripts (ML y DL)
    resultados/act2/split_por_imagen.csv una fila por imagen: grupo, conjunto, fold, subconjuntos
    resultados/act2/act2_split.png       la división en una figura

La asignación depende sólo de los 45 identificadores y de la semilla: correrlo de nuevo
da exactamente el mismo split (mismo hash).

Uso: pixi run splits
"""
import _path  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from tp3 import datos, rutas, splits  # noqa: E402

ids = pd.read_csv(rutas.MANIFEST).imagen_id.tolist() if rutas.MANIFEST.exists() else datos.listar_ids()
assert len(ids) == 45, f"Se esperaban 45 imágenes y hay {len(ids)}"
s = splits.generar_splits(ids)
splits.validar(s)
ruta = splits.guardar(s)

print(f"Split guardado en {ruta}  (semilla {s['semilla']}, hash {s['hash']})")
print(f"test ({len(s['test'])}): {s['test']}")
for k, f in enumerate(s["folds"]):
    cuenta = {c: sum(datos.grupo_de(i) == c for i in f) for c in datos.CLASES}
    marca = "  <- validación segmentación" if k == s["segmentacion"]["fold_val"] else ""
    print(f"fold {k} ({len(f)}) {cuenta}: {f}{marca}")
print(f"train segmentación: {len(s['segmentacion']['train'])} imágenes")
for n, sub in s["eficiencia_datos"].items():
    print(f"eficiencia {n:>5}: {sub}")

# ---------------------------------------------------------------- tabla por imagen
salida = rutas.RESULTADOS / "act2"
salida.mkdir(parents=True, exist_ok=True)
filas = []
for i in ids:
    fila = dict(imagen_id=i, grupo=datos.grupo_de(i), conjunto_segmentacion=splits.conjunto_de(i, s),
                fold_clasificacion=splits.fold_de(i, s))
    for n in ("3", "6", "10"):
        fila[f"subconjunto_eficiencia_{n}"] = i in s["eficiencia_datos"][n]
    filas.append(fila)
tabla = pd.DataFrame(filas)
tabla.to_csv(salida / "split_por_imagen.csv", index=False)
print(f"\n{salida / 'split_por_imagen.csv'}")
print(tabla.groupby(["conjunto_segmentacion", "grupo"]).size().unstack().to_string())

# ---------------------------------------------------------------- figura
COLOR = {"train": "#1baf7a", "val": "#2a78d6", "test": "#eb6834"}  # categóricos validados
NOMBRE = {"sano": "Sano", "glaucoma": "Glaucoma", "rd": "Retinopatía diabética"}
fig, ax = plt.subplots(figsize=(10, 2.8))
fig.patch.set_facecolor("#fcfcfb")
ax.set_facecolor("#fcfcfb")
for fila_k, g in enumerate(datos.CLASES):
    for n in range(1, 16):
        i = f"{n:02d}_{ {'sano': 'h', 'glaucoma': 'g', 'rd': 'dr'}[g] }".replace(" ", "")
        c = splits.conjunto_de(i, s)
        borde = "#0b0b0b" if i in s["eficiencia_datos"]["3"] else "#fcfcfb"
        ax.add_patch(plt.Rectangle((n - 1, 2 - fila_k), 0.92, 0.88, color=COLOR[c], ec=borde, lw=2))
        texto = "T" if c == "test" else f"f{splits.fold_de(i, s)}"
        ax.text(n - 1 + 0.46, 2 - fila_k + 0.44, texto, ha="center", va="center", color="white", fontsize=8,
                fontweight="bold")
ax.set_xlim(0, 15)
ax.set_ylim(0, 3)
ax.set_xticks([k + 0.46 for k in range(15)], [f"{k + 1:02d}" for k in range(15)], fontsize=8)
ax.set_yticks([2.44, 1.44, 0.44], [NOMBRE[g] for g in datos.CLASES], fontsize=9)
for lado in ax.spines.values():
    lado.set_visible(False)
ax.tick_params(length=0, colors="#52514e")
leyenda = [plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in ("train", "val", "test")]
ax.legend(leyenda, ["entrenamiento (folds 1-4)", "validación (fold 0)", "test (T): sólo al final"],
          loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.5)
ax.set_title(f"División por imagen (semilla {s['semilla']}, hash {s['hash']}); borde negro = subconjunto de 3 imágenes",
             loc="left", fontsize=10, fontweight="bold", color="#0b0b0b")
fig.savefig(salida / "act2_split.png", bbox_inches="tight", dpi=150)
print(f"{salida / 'act2_split.png'}")
