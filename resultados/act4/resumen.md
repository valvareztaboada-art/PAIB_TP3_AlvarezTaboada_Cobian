# Actividad 4 — ML clásico para clasificación de imágenes

Tarea: clasificar cada imagen como sana, glaucoma o retinopatía diabética (RD). La unidad de muestra
es la **imagen** (= sujeto). Todo se evalúa en las **36 imágenes de desarrollo** (12 por grupo); las
9 de test no se usan para ninguna decisión y quedan para la Act. 7.

Reproducir (en orden):

```bash
pixi run act4-mascaras          # máscaras de vasos predichas fuera de fold (~25 min)
pixi run act4-descriptores      # descriptores por imagen y comparación GT vs predicha (~4 min)
pixi run act4-clasificacion     # CV anidada, importancia, modelos finales (~35 min)
```

## Secuencia de decisiones

| | |
|---|---|
| ¿Qué quiero decidir? | Si la retina es sana, con glaucoma o con retinopatía diabética |
| Unidad de muestra | Imagen (= sujeto) |
| X | 104 descriptores por imagen: 24 vasculares (desde el gold standard o desde la segmentación predicha) y 80 de textura, en 4 ROIs |
| y | Grupo de HRF según el sufijo del archivo (`_h`, `_g`, `_dr`) |
| Split | 36 imágenes de desarrollo en los 5 folds estratificados del split (Act. 2); test reservado |
| Modelos | k-NN, SVM y Random Forest (más un Dummy) dentro de un `Pipeline`, con CV anidada |
| Evaluación | Accuracy balanceada, matriz de confusión y métricas por clase fuera de fold; media y desvío entre folds y entre 11 particiones |
| ¿Generaliza? | Train ~1,0 contra validación ~0,6: memoriza; ver la sección 4 |

**Orden de las operaciones:**
1. Segmentación fuera de fold (Act. 3).
2. Esqueleto y medidas por ROI, y textura sobre la imagen.
3. Dentro de cada fold de entrenamiento: imputación → escalado → selección (SelectKBest) →
   clasificador.

La imputación va primero porque el escalado y la prueba F no admiten valores faltantes. Una ROI sin
ramas de ≥ 10 px no tiene tortuosidad: no pasó en estas 45 imágenes, pero puede pasar con una imagen
degradada (Act. 8). El escalado va antes de la selección y del clasificador
porque k-NN y SVM dependen de las distancias. La selección va dentro del fold porque, con p ≫ n,
elegir features con todas las imágenes contamina la validación.

## 1. ROIs (`config/landmarks.csv`, `src/tp3/rois.py`, `act4_rois.png`)

HRF no trae la fóvea, y en 2 imágenes los dos expertos no coinciden en el disco. La posición del
disco viene de los expertos de HRF. La fóvea se propuso automáticamente: es el mínimo de la imagen
muy suavizada, a 1,8–3,2 diámetros de disco del disco y hacia el centro. Después se revisaron las
45 imágenes a mano en el widget (Datos › Disco óptico y fóvea): se corrigieron 9 discos y 19 fóveas.
La distancia disco–fóvea quedó en una mediana de 2,41 diámetros de disco (1,96–3,12), dentro del
rango anatómico habitual.

| ROI | Definición | Por qué |
|---|---|---|
| peripapilar | anillo entre 1 y 2 radios de disco alrededor del centro del disco | zona donde el glaucoma adelgaza la capa de fibras y afina los vasos |
| macular | círculo de 1 diámetro de disco de radio alrededor de la fóvea | zona avascular y arcadas finas; donde aparecen exudados, hemorragias y microaneurismas de la RD |
| periferia | el resto del FOV | red vascular general |
| fov | todo el campo | descriptores globales |

El disco en sí (r < 1 radio) queda fuera de las tres ROIs: es muy brillante y dominaría la textura.

## 2. Descriptores (`descriptores_textura.csv`, `descriptores_vasculares.csv`)

En cada una de las 4 ROIs se calculan:

- **6 descriptores vasculares** (con las herramientas de estructura del TP2): densidad, longitud del
  esqueleto, bifurcaciones y extremos (estos tres por cada 100 000 px de ROI), calibre medio
  (2·EDT sobre el esqueleto) y tortuosidad mediana de las ramas de ≥ 10 px.
- **20 descriptores de textura** sobre la imagen preprocesada:
  - intensidad media y desvío;
  - LBP uniforme (P=8 R=1 y P=16 R=2): entropía y uniformidad;
  - Gabor (λ = 4, 8 y 16 px): magnitud media y anisotropía entre orientaciones;
  - Wavelet db2: energía de detalle en los niveles 1–3;
  - GLCM con radiomics (32 niveles, distancia 1): contraste, entropía, energía, IDM y correlación.

En total: 24 vasculares por versión de la máscara y 80 de textura, es decir, 104 features para 36
imágenes.

### Gold standard vs segmentación predicha (`comparacion_gt_pred.csv`, `act4_gt_vs_pred.png`)

Para que los descriptores "predichos" no tengan leakage, la máscara de cada imagen de desarrollo la
produce un Random Forest de la Act. 3 **que no vio esa imagen**. Se reentrena sin el fold de la
imagen, con los mismos hiperparámetros, umbral y limpieza; para el fold 0 se usa el modelo final de
la Act. 3, que se entrenó con los folds 1–4. Dice fuera de fold: **0,775 ± 0,053**, el mismo nivel que
en la validación de la Act. 3, y parejo entre folds (0,76–0,79) (`segmentacion_oof.csv`). Las 9 de test se
predicen con el modelo final y no se calculan sus métricas.

| Descriptor global | Spearman GT–pred | Sesgo pred | Diferencia entre grupos, GT (p Kruskal) | Diferencia entre grupos, pred (p) |
|---|---|---|---|---|
| densidad | 0,64 | −12 % | **< 0,001** (sano 0,116 · glauc. 0,087 · RD 0,086) | 0,10 (0,092 · 0,080 · 0,083) |
| longitud | 0,56 | −26 % | 0,48 | 0,17 |
| bifurcaciones | 0,28 | −14 % | 0,33 | 0,02 |
| extremos | 0,01 | +10 % | 0,05 | 0,004 |
| calibre | 0,50 | +16 % | **< 0,001** (5,99 · 4,40 · 4,48 px) | 0,20 (5,78 · 5,51 · 5,66 px) |
| tortuosidad | 0,74 | 0 % | 0,006 | 0,003 |

- **Medidas robustas a la segmentación:** densidad y tortuosidad se conservan bien.
- **Medidas sensibles:** longitud y bifurcaciones se subestiman, porque el modelo pierde vasos
  finos. Los extremos casi no se correlacionan (ρ = 0,01): dependen de dónde se corta cada vaso
  fragmentado.
- **Se confirma la observación de la Act. 1.** Con el gold standard, los sanos tienen vasos claramente más
  gruesos y más densidad que los otros dos grupos. Con la segmentación predicha, esa diferencia casi
  desaparece. En el panel de calibre de `act4_gt_vs_pred.png`, los sanos forman un grupo aparte en
  el eje del gold standard y no en el de la predicción. Lo que separa a los sanos en el gold standard
  es, en buena parte, **cómo se anotaron** (los vasos finos casi no se marcaron en los sanos), no la
  anatomía.

## 3. Clasificación (`src/tp3/ml/clasificacion.py`)

- **Pipeline:** imputación (mediana) → StandardScaler → SelectKBest (ANOVA F) → k-NN / SVM / Random
  Forest, más un Dummy (clase más frecuente) como línea de base.
- **Por qué todo va dentro del pipeline:** con p ≫ n, elegir features con las 36 imágenes antes de la
  CV daría resultados optimistas. Por eso la selección se ajusta sólo con el fold de entrenamiento.
- **CV anidada:**
  - externa: los 5 folds estratificados del split (Act. 2);
  - interna: 3 folds estratificados dentro de cada fold externo, para elegir los hiperparámetros y k
    (5, 10, 20 o todas);
  - métrica: accuracy balanceada.
- **Grillas:**
  - k-NN: k ∈ {1, 3, 5, 7, 9}, con pesos uniformes o por distancia;
  - SVM lineal: C ∈ {0,01, 0,1, 1, 10};
  - SVM RBF: C ∈ {0,1, 1, 10, 100}, γ ∈ {scale, 0,01};
  - RF: 300 árboles, profundidad {sin límite, 3}, hoja mínima {1, 3}.
- **Repeticiones:** la misma CV con 10 particiones al azar más (semillas 1–10), para ver cuánto depende
  el resultado de cómo se reparten las imágenes.
- **Conjuntos de features:** textura; vascular (GT); vascular (pred); textura + vascular (GT);
  textura + vascular (pred).

### Resultados (`cv_resumen.csv`, `cv_por_fold.csv`, `act4_cv.png`)

Accuracy balanceada en validación. Azar = 0,33.

| Features | k-NN | SVM | Random Forest | Train (RF) |
|---|---|---|---|---|
| textura | 0,59 ± 0,19 · 0,56 ± 0,07 | 0,50 ± 0,25 · 0,58 ± 0,04 | 0,62 ± 0,19 · 0,59 ± 0,04 | 0,98 |
| vascular (GT) | 0,90 ± 0,11 · 0,84 ± 0,04 | 0,79 ± 0,22 · 0,84 ± 0,04 | **0,92 ± 0,08 · 0,90 ± 0,03** | 0,99 |
| vascular (pred) | 0,59 ± 0,16 · 0,54 ± 0,06 | 0,61 ± 0,09 · 0,55 ± 0,07 | 0,62 ± 0,10 · 0,60 ± 0,07 | 0,99 |
| textura + vascular (GT) | 0,74 ± 0,23 · 0,77 ± 0,04 | 0,77 ± 0,25 · 0,78 ± 0,04 | 0,79 ± 0,25 · 0,82 ± 0,04 | 0,99 |
| textura + vascular (pred) | 0,67 ± 0,13 · 0,63 ± 0,07 | 0,59 ± 0,20 · **0,66 ± 0,04** | 0,64 ± 0,17 · 0,59 ± 0,05 | 1,00 |

En cada celda hay dos valores:
- primero, la media ± desvío entre los 5 folds del split;
- segundo, la media ± desvío de las medias de las 11 particiones (la del split y 10 al azar).

El Dummy da 0,33 en todos los casos.

**Mejor modelo aplicable a una imagen nueva:** sólo cuentan los que no usan el gold standard, porque
en una imagen nueva no lo hay. El criterio, fijado antes de mirar los resultados, fue la mayor media
sobre las 11 particiones. Ganó la **SVM con textura + vascular predicho: 0,66 ± 0,04**. Las diferencias
con k-NN (0,63) y RF (0,59) están dentro de la variabilidad entre particiones, así que el ranking entre
los tres no es confiable.

### Matriz de confusión y métricas por clase (`act4_confusion.png`, `predicciones_oof.csv`)

Predicciones fuera de fold de las 36 imágenes, con los folds del split.

| Modelo | Sensibilidad sano | Sensibilidad glaucoma | Sensibilidad RD | F1 sano / glauc. / RD |
|---|---|---|---|---|
| SVM · textura + vascular (pred) | 0,58 | 0,58 | 0,58 | 0,54 / 0,52 / 0,74 |
| RF · vascular (GT) | 0,92 | 1,00 | 0,83 | 0,96 / 0,89 / 0,91 |

Con los descriptores predichos:
- la confusión principal es **sano ↔ glaucoma** (5 y 5 imágenes);
- la RD se reconoce mejor: ninguna imagen sana o con glaucoma se clasifica como RD (precisión 1,0), y
  7 de 12 RD se clasifican bien.

Es lo esperable con estos descriptores. El signo principal del glaucoma es la excavación del disco
óptico (la relación copa/disco), y el disco quedó afuera de las ROIs a propósito. Un descriptor de la
excavación (Act. 6: la CNN ve el disco) es lo que falta para separar glaucoma de sano.

### Importancia de las features (`importancia_permutacion.csv`, `seleccion_frecuencia.csv`, `act4_importancia.png`)

- **Cómo se midió:**
  - con permutación en el fold de validación: mide lo que el modelo usa para generalizar, no para
    memorizar;
  - permutando juntas las columnas de cada familia en cada ROI, porque las features de una misma
    familia están correlacionadas y una por una se taparían entre sí;
  - y la frecuencia con que SelectKBest elige cada feature en los 55 folds.
- **El peso está en la mácula y en el anillo peripapilar, en los tres modelos.** Familias más importantes:
  vascular · macular, vascular · peripapilar, GLCM y Gabor · macular, y anisotropía de Gabor en la
  periferia.

Features más elegidas (vascular predicho; medianas sano / glaucoma / RD):

| Feature | Elegida en | Sano | Glaucoma | RD | p Kruskal |
|---|---|---|---|---|---|
| extremos · peripapilar | 96 % | 70 | 59 | 94 | < 0,001 |
| energía wavelet nivel 1 · macular | 96 % | 5,1·10⁻⁴ | 5,0·10⁻⁴ | 6,8·10⁻⁴ | 0,004 |
| Gabor λ=4 · macular | 93 % | 0,022 | 0,020 | 0,024 | 0,003 |
| contraste GLCM · macular | 91 % | 0,79 | 0,64 | 0,94 | 0,003 |
| densidad vascular · macular | 89 % | 0,059 | 0,045 | 0,027 | 0,002 |
| longitud · macular | 89 % | 1699 | 1335 | 855 | 0,002 |

**¿Tienen sentido clínico?** En parte sí, con cuidado:

- **RD:** la mácula tiene más textura fina (energía wavelet de nivel 1, Gabor λ = 4 px y contraste
  GLCM más altos). Encaja con exudados, hemorragias y microaneurismas, que son estructuras chicas y
  contrastadas en la mácula. La RD también tiene menos vaso segmentado en la mácula y más extremos
  alrededor del disco. Esto puede reflejar pérdida capilar real o que el segmentador corta los vasos
  donde hay lesiones (el Dice de RD es el más bajo: 0,73 contra 0,82 en sanos). Con estos datos no se
  puede distinguir entre las dos explicaciones.
- **Glaucoma:** tiene menos densidad y longitud vascular en la mácula, y menos extremos y
  bifurcaciones. Encaja con la reducción del calibre y de la red vascular descrita en el glaucoma,
  pero el efecto es chico y se superpone con los sanos.
- **Con el gold standard,** lo que más pesa es la densidad macular y el calibre en la periferia: justo
  las medidas en las que el estilo de anotación separa a los sanos (sección 2).

## 4. Preguntas de la consigna

**¿El modelo memoriza las imágenes de entrenamiento?** Sí.
- El Random Forest llega a 0,99–1,00 de accuracy en train con cualquier conjunto de features.
- k-NN y SVM llegan a 0,93–1,00 con textura + vascular predicho, frente a ~0,6 en validación.
- Con 29 imágenes de entrenamiento y hasta 104 features, cualquier modelo flexible separa el train
  perfectamente.
- Lo que limita el sobreajuste es la selección de features y la regularización, elegidas por CV
  interna. Pero la CV interna, con ~19 imágenes, elige hiperparámetros distintos en cada fold:
  la SVM con textura + vascular predicho alterna entre RBF y lineal, con k = 20 o todas. Es decir,
  también la elección de hiperparámetros es inestable.

**¿Cuánto cambian los resultados de un fold a otro?** Mucho.
- Con 7–8 imágenes por fold, cada imagen pesa 12–14 % de la accuracy del fold.
- En varias combinaciones, los folds de un mismo modelo van de 0,11 a 1,00. Por ejemplo,
  la SVM con textura + vascular predicho va de 0,28 a 0,83 en los folds del split.
- El desvío entre folds (0,1–0,25) es mucho mayor que el desvío entre particiones (0,03–0,07).

**¿Qué tan confiable es el promedio?** Poco, como estimación puntual.
- Con 36 imágenes, una accuracy de ~0,65 tiene un error estándar binomial de ~0,08: los intervalos
  son anchos.
- Por eso se repitió la CV con 10 particiones. Algunas cifras que reporta un único split cambian al
  repetir: la SVM con textura da 0,50 con los folds del split y 0,58 de media en las 11 particiones.
- Lo que sí es robusto:
  - todos los modelos superan al azar con cualquier conjunto de features;
  - los descriptores del gold standard dan mucho más que los predichos (0,84–0,90 contra 0,54–0,66),
    en todas las particiones;
  - las diferencias entre k-NN, SVM y RF con las mismas features no son significativas.

## 5. Conclusiones

1. **Separar sano / glaucoma / RD con descriptores clásicos de la red vascular y la textura funciona
   moderadamente:** 0,66 ± 0,04 de accuracy balanceada con lo disponible en una imagen nueva, contra
   0,33 del azar. La RD es la clase más reconocible; sano y glaucoma se confunden.
2. **El 0,90 que se obtiene con el gold standard no es alcanzable en la práctica y es en buena parte
   un artefacto de la anotación,** porque los vasos finos casi no se anotaron en los sanos. Un
   clasificador evaluado con descriptores del gold standard sobrestima mucho lo que puede hacer con
   imágenes reales. Por eso el modelo final (y la comparación con DL de la Act. 7) usa los
   descriptores predichos.
3. **Agregar textura a los vasculares del gold standard empeora** (0,90 → 0,82): con p ≫ n, sumar 80
   features poco informativas diluye las buenas, aun con selección dentro del fold.
4. **Para mejorar:** descriptores del disco óptico (relación copa/disco) para el glaucoma, y más
   imágenes. Con 36 imágenes, el error de estimación (~0,08) es del mismo orden que las diferencias
   entre modelos.

## Modelos finales y widget

- **Modelos finales:** `modelos/ml_clf_{knn,svm,rf}.joblib` y `.json`, con textura + vascular
  predicho, entrenados con las 36 imágenes de desarrollo y los hiperparámetros elegidos por CV. El
  `.json` guarda las features usadas, los hiperparámetros y las métricas de la CV. El mejor en la CV
  es la SVM. Se evalúan en test en la Act. 7.
- **Descriptores › Descriptores por imagen HRF:**
  - muestra las ROIs y la máscara fuera de fold de cada imagen;
  - calcula su vector de descriptores y lo compara con la mediana de cada grupo.
- **Clasificar › ML clásico:**
  - muestra la tabla de la CV;
  - para cada imagen, muestra la predicción fuera de fold (el modelo no la vio) y la del modelo
    final, aclarando si la vio al entrenar.

Experimentos registrados en `resultados/resultados_tp3.csv`:
- 20 de clasificación (5 conjuntos × 4 modelos): fila AGREGADO con la matriz, las métricas por clase,
  la accuracy balanceada por fold y la de las 10 particiones, y una fila por imagen con su predicción
  fuera de fold y sus probabilidades;
- 1 de segmentación fuera de fold.

## Archivos

| Archivo | Contenido |
|---|---|
| `mascaras_oof/` | máscara de vasos predicha de cada imagen (desarrollo: fuera de fold; test: modelo final) |
| `segmentacion_oof.csv` | Dice, IoU, sensibilidad y especificidad fuera de fold por imagen de desarrollo |
| `descriptores_textura.csv`, `descriptores_vasculares.csv` | vector de descriptores por imagen (45, con conjunto y fold) |
| `comparacion_gt_pred.csv` | correlación, sesgo y diferencias entre grupos de cada descriptor vascular, GT vs predicho |
| `cv_por_fold.csv` | por conjunto, modelo, partición y fold: accuracy en train y validación, hiperparámetros y features elegidas |
| `cv_resumen.csv` | resumen por conjunto y modelo |
| `predicciones_oof.csv` | predicción y probabilidades fuera de fold por imagen (folds del split) |
| `importancia_permutacion.csv` | caída de accuracy balanceada por familia · ROI y por feature |
| `seleccion_frecuencia.csv` | frecuencia de selección de cada feature y test de Kruskal-Wallis |
| `act4_*.png` | figuras |
