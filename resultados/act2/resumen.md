# Actividad 2 — Validación sin data leakage

Regenerar: `pixi run splits` (división, tabla y figura) y `pixi run act3-anotacion` /
`pixi run act2-leakage-vecinos` (experimentos de leakage, que necesitan las features de la Act. 3).

## Unidad de split: la imagen

En HRF cada imagen es una persona distinta: la imagen es la unidad biológicamente independiente.
Aunque los modelos se entrenen con píxeles (ML) o parches (DL), el reparto se hace por imagen
completa: si una imagen está en validación o test, ninguno de sus píxeles ni parches se usa para
entrenar, y el modelo se evalúa sobre retinas que nunca vio.

## División (`config/splits.json`, `split_por_imagen.csv`, `act2_split.png`)

Semilla 42, hash `2bff0994171d`. La asignación depende sólo de los 45 identificadores y de la
semilla; volver a correr `pixi run splits` da el mismo archivo.

| Conjunto | Imágenes | Sano / glaucoma / RD | Uso |
|---|---|---|---|
| **Test** | 9 | 3 / 3 / 3 | Una sola vez, al final, igual para ML y DL |
| Desarrollo | 36, en 5 folds estratificados por grupo (7–8 imágenes, 2–3 por grupo) | 12 / 12 / 12 | |
| ↳ Validación de segmentación | 8 (fold 0) | 3 / 2 / 3 | Hiperparámetros, umbral, limpieza, época de parada |
| ↳ Entrenamiento de segmentación | 28 (folds 1–4) | 9 / 10 / 9 | Entrenar |
| ↳ Clasificación | las 36 en validación cruzada de 5 folds | 12 / 12 / 12 | Act. 4 y 6 |

Test: 01_g, 03_dr, 07_dr, 07_h, 08_h, 09_g, 10_dr, 10_h, 14_g. Validación: 02_dr, 04_dr, 04_g,
04_h, 06_h, 07_g, 14_h, 15_dr.

**Por qué así:** con 45 imágenes, separar test y validación fijos deja pocas imágenes; se reserva
un test chico pero de los tres grupos (9, 20 %) y el resto se organiza en folds. La segmentación
tiene millones de píxeles por imagen y entrenar varias veces es caro: usa un fold fijo como
validación. La clasificación tiene una muestra por imagen (36 en total): con tan pocas, una sola
partición sería muy variable, por eso usa los 5 folds (lo pide la consigna). Los folds son los
mismos para todas las tareas, así las máscaras "fuera de fold" de la Act. 4 se construyen con la
misma partición.

`split_por_imagen.csv` marca también los subconjuntos anidados de 3 ⊂ 6 ⊂ 10 imágenes de
entrenamiento (uno por grupo, dos por grupo, …) para la curva de eficiencia en datos de la Act. 7:
ML y DL los usan iguales. El de 3 imágenes (01_h, 05_g, 11_dr) es el que se usó para los trazos.

## Sin fugas de información

- `splits.validar` comprueba que test, folds, train y validación no compartan imágenes y que los
  subconjuntos estén anidados; corre cada vez que un script lee el split (y en `tests/test_splits.py`).
- Escalado, selección de features y PCA van dentro de un `sklearn.Pipeline`: se ajustan sólo con
  train y se aplican igual a validación y test.
- Hiperparámetros, umbral y limpieza morfológica se eligen en validación (Act. 3).
- Ningún modelo se entrenó, se ajustó ni se evaluó con imágenes de test en las Act. 1–4. Las
  features y muestras de píxeles se calcularon sólo para las 36 de desarrollo. El widget avisa si
  se mira una imagen de test.
- Los análisis descriptivos de la Act. 1 (contraste por canal, calibre, desbalance, iluminación) se
  calcularon sobre las 45 imágenes, antes de fijar el split. Son propiedades de la base, no
  desempeño de un modelo, y las decisiones no cambian si se excluye el test: con las 36 de
  desarrollo, el verde sigue siendo el canal de mayor CNR en 36 de 36 imágenes (0,73 ± 0,17) y ×2
  conserva el 98,3 % de los vasos de ≤ 3 px (peor imagen 93,4 %).
- En la Act. 4 se calcularon descriptores y máscaras predichas también para las 9 de test (con el
  segmentador final, que no las vio), para usarlos en la Act. 7. No intervinieron en ninguna
  decisión: escalado, selección, hiperparámetros y elección del modelo usan sólo las 36.
- Cada fila de `resultados/resultados_tp3.csv` guarda la semilla, el hash del split y qué imágenes
  hay en cada conjunto (`esquema_split`).

## Experimento: mezclar píxeles al azar vs separar por imagen

Mismo modelo (Random Forest de la Act. 3), mismas features; sólo cambia cómo se separan los píxeles.
Filas en el CSV con `conjunto_evaluado` = "leakage: …" y "leakage con vecinos: …";
detalle en `resultados/act3/leakage.csv`, `leakage_vecinos.csv` y `act3_leakage.png`.

**1. Píxeles dispersos** (4000 por imagen, de las 36 de desarrollo; test 20 % al azar vs las 8 de validación):

| Separación | Dice | AUC-PR | Imágenes de test vistas en train |
|---|---|---|---|
| Por imagen | 0,890 | 0,958 | 0 de 8 |
| Mezclado | 0,889 | 0,959 | 36 de 36 |

Sin diferencia. Entre 4000 píxeles al azar de 1,7 millones casi nunca hay un vecino de un píxel
de test en train, y el Random Forest regularizado (hojas de ≥ 5 píxeles) no memoriza.

**2. Bloques densos de píxeles vecinos** (6 bloques de 48×48 por imagen, 10 de train y 8 de validación):

| Modelo | Por imagen | Mezclado | Diferencia |
|---|---|---|---|
| Random Forest elegido (hojas ≥ 5) | 0,846 | 0,912 | +0,07 |
| Random Forest que memoriza (hojas de 1) | 0,847 | 0,926 | +0,08 |
| k-NN, k = 1 | 0,757 | 0,943 | **+0,19** |

**Explicación.** Al mezclar píxeles contiguos, cada píxel de test tiene en train a sus vecinos
inmediatos, con casi las mismas features (los filtros miran ventanas de varios píxeles: Gauss σ = 8,
Gabor λ = 16) y la misma etiqueta. El modelo no necesita generalizar: le alcanza con recordar, y
cuanto más memoriza, más se infla el resultado. k-NN con k = 1 pasa de ser el peor a parecer el
mejor. Además, train y test comparten la retina: la misma iluminación, el mismo calibre de vasos y el
mismo criterio del anotador (la Act. 1 mostró que el estilo de anotación difiere entre grupos). El
split por imagen es la única forma de estimar el desempeño sobre retinas nuevas, que es para lo que
se usaría el modelo; el primer experimento muestra que el riesgo depende de cuán correlacionadas
estén las muestras y de cuánto memorice el modelo, y el segundo, que el riesgo es real.
