# Actividad 3 — ML clásico para segmentación de píxeles

Todo se evalúa en **validación** (8 imágenes, fold 0); el test no se usa hasta la comparación
final. Resolución de trabajo ×2, métricas dentro del FOV, por imagen y luego promediadas.
Regenerar: `pixi run act3-muestras`, `act3-modelos`, `act3-seleccion`, `act3-no-supervisado`,
`act3-anotacion`, `act2-leakage-vecinos`, `act3-figuras`. Cada experimento tiene sus filas en
`resultados/resultados_tp3.csv`.

## Secuencia de decisiones

| | |
|---|---|
| ¿Qué quiero decidir? | Si cada píxel del FOV es vaso o fondo |
| Unidad de muestra | Píxel |
| X | 41 feature maps por píxel (abajo), sobre el verde preprocesado |
| y | Gold standard de HRF a ×2 |
| Split | Por imagen: 28 de entrenamiento, 8 de validación (Act. 2) |
| Modelos | k-NN, SVM y Random Forest dentro de un `Pipeline` |
| Evaluación | AUC-PR para elegir hiperparámetros; Dice, IoU, Se, Sp por imagen tras umbral y limpieza |

**Orden de las operaciones:** preprocesamiento (Act. 1) → features → (escalado → selección o
PCA, ajustados en train) → clasificador → mapa de probabilidad → umbral → apertura → cierre →
objetos pequeños. El escalado y la selección van dentro del `Pipeline` para que se ajusten sólo
con train y se apliquen igual a cualquier imagen.

## Feature maps (`src/tp3/ml/features.py`)

41 mapas, reutilizando `tp2.texture.multiscale` y `tp2.texture.gabor_bank`, con escalas elegidas
según el calibre medido en la Act. 1 (vasos de ~1,5 a ~10 px a ×2): intensidad; Gauss, LoG
normalizado y DoG a σ = 1, 2, 4, 8; magnitud del gradiente a σ = 1, 2, 4; Gabor λ = 4, 8, 16 px ×
4 orientaciones y su máximo por λ (invariante a la rotación); autovalor mayor de la Hessiana a
σ = 1, 2, 3; Frangi; LBP uniforme (8,1) y (16,2) promediado en 5×5 (el código LBP es categórico,
no se puede usar como distancia); media y desvío locales en 5 y 11 px.

## Construcción de (X, y) y desbalance

Por imagen de entrenamiento: 2000 píxeles de vaso y 2000 de fondo dentro del FOV erosionado; la
mitad del fondo sale del anillo de 1–5 px alrededor de los vasos (bordes, vasos finos no anotados:
donde el modelo se equivoca). Total 112 000 píxeles. k-NN y SVM usan 500 por imagen (14 000)
porque su costo de predicción crece con el entrenamiento y hay que predecir ~1,7 M píxeles por
imagen. Para comparar hiperparámetros se usa una muestra **natural** de 20 000 píxeles por imagen
de validación (9,4 % de vaso), en las condiciones reales de uso.

Consecuencia: con muestreo balanceado la probabilidad queda calibrada a un prior 50/50 y el
umbral óptimo no es 0,5 (`act3_umbral.png`): 0,66 (k-NN), 0,63 (SVM), 0,76 (RF).

## Escalado

k-NN decide por distancias y la SVM por productos internos o distancias (kernel RBF): sin escalar,
una feature de rango grande (p. ej. un Gabor de λ = 16 o el desvío local) dominaría a las demás.
Se usa `StandardScaler` ajustado en train. El Random Forest compara una feature por vez contra un
umbral: cualquier transformación monótona deja los mismos cortes, no necesita escalado.

## Hiperparámetros (`grilla_hiperparametros.csv`, `act3_grilla.png`)

| Modelo | Grilla | Elegido (máx. AUC-PR) | AUC-PR | Predicción |
|---|---|---|---|---|
| k-NN | k ∈ {5, 15, 31, 61} × pesos uniformes / distancia | k = 61, distancia | 0,823 | 26 s/Mpx |
| SVM | lineal y RBF, C ∈ {0,1, 1, 10} | lineal, C = 10 | 0,818 | 29 s/Mpx |
| Random Forest | árboles {100, 300} × profundidad {10, 20, sin límite} × hoja {1, 5} | 300, sin límite, hoja ≥ 5 | 0,849 | 7 s/Mpx |

- k-NN mejora con k: con pocos vecinos sobreajusta al ruido de los píxeles. Como el mejor quedó en
  el borde, se verificó k = 121, 201 y 401: 0,824, 0,824 y 0,818 (meseta; `knn_k_ampliado.csv`).
- La SVM **lineal superó a la RBF** (0,818 vs 0,801): con estas 41 features los vasos son casi
  linealmente separables, y la RBF predice ~3 veces más lento (~200 s/Mpx con 4200 vectores soporte).
- En el RF, limitar el tamaño de hoja (≥ 5) regulariza; la profundidad importa poco.

## Resultados en validación (8 imágenes completas, `mejores_modelos.csv`, `act3_validacion.png`)

| Modelo | Limpieza (elegida en val) | Dice | IoU | Se | Sp | AUC-PR | Inferencia por imagen |
|---|---|---|---|---|---|---|---|
| Frangi (sin aprendizaje) | cierre 1, objetos < 30 px | 0,592 ± 0,089 | – | 0,493 | 0,984 | 0,526 | ~5 s |
| k-NN | cierre 1, objetos < 100 px | 0,762 ± 0,061 | 0,619 | 0,740 | 0,981 | 0,818 | 55 s |
| SVM | cierre 1, objetos < 400 px | 0,762 ± 0,052 | 0,619 | 0,729 | 0,982 | 0,809 | 49 s |
| **Random Forest** | cierre 1, objetos < 100 px | **0,778 ± 0,056** | **0,639** | 0,743 | **0,984** | **0,848** | **10 s** |

(Más ~13 s por imagen para calcular las features, comunes a los tres.)

Por grupo (RF): sano 0,834 · glaucoma 0,780 · **retinopatía diabética 0,720**. Las lesiones de la
RD (hemorragias, microaneurismas) también son estructuras oscuras y se confunden con vasos.

**Estructura vascular (RF vs gold standard, error relativo medio):** longitud del esqueleto −22 %,
bifurcaciones +10 %, extremos +35 %, calibre +21 %, tortuosidad ±0 %. El modelo pierde vasos finos
(menos longitud), dibuja los vasos más gruesos y corta algunos en fragmentos (más extremos). Frangi
tenía +270 % de bifurcaciones y +410 % de extremos: el ML da una red mucho más coherente.

**Umbral y limpieza:** elegidos maximizando el Dice medio en validación. Entre configuraciones a
menos de 0,001 de Dice se elige la más simple y menos agresiva (un objeto mínimo grande también
borra fragmentos de vasos finos verdaderos). La apertura nunca ayudó: borra vasos de 1–2 px. El
cierre de radio 1 reconecta cortes. En la SVM el objeto mínimo llega al borde de la grilla
(400 px; +0,0014 de Dice frente a 200): deja más fragmentos espurios sueltos que los otros.

**Dónde fallan (`act3_ejemplo.png`, `mascaras/*_tp_fp_fn.png` y la capa TP/FP/FN del widget):**
FN en los vasos más finos, sobre todo en la periferia, y en los vasos dentro del disco óptico, que
está saturado y deja sin contraste; FP en los bordes de los vasos (los dibujan algo más gruesos) y en
el borde del disco óptico, donde el salto de intensidad se parece a la curvatura de un vaso (ver
`mascaras/04_h__ml_seg_rf_tp_fp_fn.png`). La entropía se concentra en los bordes y en los vasos finos. La "probabilidad"
de la SVM es su función de decisión pasada por una sigmoide: no está calibrada, por eso su mapa de
entropía es alto en casi toda la imagen y no sirve para comparar incertidumbre.

## Selección de features y PCA (`seleccion_features.csv`, `act3_seleccion.png`, `act3_importancias.png`)

AUC-PR en la muestra natural de validación (selección y PCA ajustados en train):

| Variante | n | Random Forest | k-NN |
|---|---|---|---|
| Completo | 41 | **0,846** | **0,818** |
| Varianza (> 0,01 tras min-max) | 19 | 0,833 | 0,810 |
| Correlación (\|ρ\| ≤ 0,95) | 32 | 0,844 | 0,815 |
| Importancia RF (top 10) | 10 | 0,802 | 0,777 |
| Permutación (top 10, en train separado por imagen) | 10 | 0,820 | 0,799 |
| PCA 95 % de la varianza | 15 comp. | 0,835 | 0,816 |

- El conjunto completo es el mejor; quitar redundantes por correlación (−9 features) casi no
  cambia nada. Diez features no alcanzan.
- El umbral de varianza sobre features llevadas a [0, 1] es engañoso: un par de valores extremos
  comprime el rango y hace parecer "casi constante" a una feature informativa (descartó 22).
- PCA resume 41 features en 15 componentes con poca pérdida, pero no mejora a k-NN.
- **Qué usa el RF:** la Hessiana (26 % de la importancia), LoG (23 %) y DoG (23 %): curvatura a
  varias escalas, que es lo que distingue una estructura alargada oscura de su fondo. La intensidad
  sola y LBP casi no aportan. Tiene sentido: el vaso se define por su forma transversal, no por su
  nivel de gris, que cambia con la iluminación.

## Referencia no supervisada (`no_supervisado.csv`)

Ajustados en cada imagen sin etiquetas; grupo vaso = el más oscuro.

| Método | Espacio | Dice | Se | Sp | Píxeles predichos como vaso |
|---|---|---|---|---|---|
| k-means | intensidad | 0,248 | 0,74 | 0,56 | 47 % |
| GMM | intensidad | 0,251 | 0,69 | 0,59 | 43 % |
| k-means | 41 features | 0,423 ± 0,299 | 0,56 | 0,65 | 37 % |
| GMM (diagonal) | 41 features | 0,030 | 0,13 | 0,27 | 68 % |

Con 2 grupos y sin etiquetas, la partición más fuerte de la imagen no es vaso/fondo (≈ 10/90)
sino zonas oscuras/claras de la retina (iluminación, mácula, periferia): casi la mitad del FOV
queda como "vaso". En el espacio de 41 features k-means a veces encuentra los vasos y a veces no
(desvío 0,30), y la GMM separa otra estructura y la regla del grupo más oscuro elige mal. Las
etiquetas son las que le dicen al modelo qué partición importa.

## ¿Cuánta anotación necesita? (`curva_anotacion.csv`, `act3_anotacion.png`)

Random Forest entrenado con n píxeles anotados por imagen (mitad vaso, mitad fondo; 3 semillas):

| Píxeles anotados en total | 28 imágenes | 3 imágenes |
|---|---|---|
| ~60–150 | – | 0,70–0,71 |
| 560 (20 por imagen) | 0,731 | – |
| ~750 | – | 0,733 |
| 2 800 | 0,754 | – |
| 3 000 | – | 0,749 |
| 12 000 | – | 0,760 |
| 28 000 | 0,764 | – |
| 112 000 (máscara completa) | 0,770 | – |

- Con **unos cientos de píxeles** ya se llega a Dice ~0,73, el 95 % de lo que da la máscara
  completa; de ahí en más cada 10× de anotación agrega ~0,01–0,02.
- Las dos curvas casi se superponen: importa más **cuántos** píxeles se anotan que en cuántas
  imágenes, siempre que las pocas imágenes cubran los tres grupos.
- Con trazos en 2–3 imágenes (unos miles de píxeles) el enfoque clásico es competitivo. La
  diferencia con la máscara completa está en los **vasos finos**: los trazos los cubren poco.

**Trazos en napari** (Segmentar › ML clásico · entrenamiento con trazos): se pintan vaso (1) y
fondo (2) en 2–3 imágenes de entrenamiento, una por grupo; con esos píxeles se entrenan k-NN, SVM y
Random Forest con sus mejores hiperparámetros y se comparan, en la misma muestra de validación, con
el mismo modelo entrenado con la máscara completa. Trazos en `trazos/<id>.png` y en
`act3_trazos.png`; resultado como estrella en `act3_anotacion.png` y en las filas del CSV con
`observaciones` "Trazos: …".

Cada modelo usa una submuestra balanceada de los píxeles pintados (hasta 3500 por clase para k-NN
y SVM y 20 000 para RF): con cientos de miles de píxeles la SVM (libsvm) crece más que
cuadráticamente y no termina. Lo mismo sin napari: `pixi run act3-trazos [carpeta]`.

**Primer intento: trazos gruesos** (`trazos_primer_intento/`, cruz en `act3_anotacion.png`). Se
pintaron 531 673 píxeles (428 895 de vaso) en 01_h, 05_g y 11_dr con un pincel más ancho que los
vasos. Comparados con el gold standard, sólo el 35–50 % de lo marcado como vaso era vaso (el resto,
fondo pegado al vaso); el fondo estaba bien en un 98–100 %.

| Modelo | Trazos gruesos | Máscara completa | Diferencia |
|---|---|---|---|
| k-NN | 0,518 | 0,757 | −0,24 |
| SVM | 0,455 | 0,754 | −0,30 |
| Random Forest | 0,541 | 0,770 | −0,23 |

Con más píxeles anotados que toda la curva de anotación, el resultado es el peor: el ruido de
etiqueta (fondo etiquetado como vaso) enseña a los modelos que el borde de los vasos es vaso, y
la SVM lineal, que no puede aislar esas etiquetas contradictorias, es la más afectada. **La calidad
de la anotación importa mucho más que su cantidad**: 560 píxeles bien etiquetados (Dice 0,73)
superan a medio millón mal etiquetados. Para el segundo intento se borraron los trazos de vaso,
se conservaron los de fondo y se repintaron los vasos con pincel de 1–2 px sobre su línea central.

**Segundo intento: trazos finos** (`trazos/`, estrella en `act3_anotacion.png`, `act3_trazos.png`).
Mismo fondo; vasos repintados con pincel de 1–2 px: ~25 000 píxeles de vaso y ~103 000 de fondo.
Ahora el 82–84 % de lo marcado como vaso es vaso.

| Modelo | Trazos finos | Trazos gruesos | Máscara completa | Se (trazos finos) | Sp (trazos finos) |
|---|---|---|---|---|---|
| k-NN | **0,600** | 0,518 | 0,757 | 0,668 | 0,942 |
| SVM | 0,462 | 0,455 | 0,754 | 0,546 | 0,917 |
| Random Forest | 0,552 | 0,541 | 0,770 | 0,516 | 0,964 |

Mejora respecto del primer intento, pero queda lejos de lo que da la misma cantidad de píxeles
tomados al azar del gold standard (~0,75 con 3 imágenes). La razón es **qué** se anota, no cuánto:

- El calibre mediano de los vasos pintados es de 11–13 px (a ×2), contra 4 px en el gold
  standard: a mano se marcan los vasos gruesos, que son los que se ven. El modelo casi no ve vasos
  finos y la sensibilidad cae a 0,52–0,67.
- Sólo el 1–7 % del fondo pintado está a menos de 3 px de un vaso: faltan los casos difíciles (el
  borde de los vasos), que el muestreo del gold standard incluye a propósito (la mitad del fondo
  sale del anillo de 1–5 px).
- La SVM lineal es la más afectada: con clases tan separadas en los trazos (vasos gruesos contra
  fondo lejano) el hiperplano queda lejos de la frontera real. k-NN, que decide localmente, es la que
  mejor aprovecha los trazos.

**Respuesta a "¿cuánta anotación necesita el enfoque clásico?":** pocos cientos de píxeles alcanzan
si cubren la variedad del problema (vasos de todos los calibres, fondo pegado a los vasos, las tres
condiciones). Con trazos, el límite no es la cantidad sino el sesgo de la anotación hacia los casos
fáciles; para acercarse a la máscara completa hay que anotar deliberadamente vasos finos y bordes.
Etiquetas incorrectas (trazos gruesos) empeoran el resultado aunque haya cientos de miles.

## En el widget

| Solapa › sección | Qué hace |
|---|---|
| Descriptores › Feature maps por píxel | calcula los 41 mapas de una imagen y agrega las familias elegidas como capas |
| Segmentar › ML clásico · aplicar un modelo | probabilidad (Image), máscara final (Labels), entropía y TP/FP/FN de cualquier modelo guardado; botón para guardarlos en `mascaras/` |
| Segmentar › ML clásico · entrenar y comparar | entrena k-NN, SVM o RF (hiperparámetros editables) con la máscara completa de train, lo evalúa en validación y lo registra; botón para comparar los tres |
| Segmentar › ML clásico · entrenamiento con trazos | capa de trazos por imagen de train; entrena y compara los tres modelos con lo pintado |

## Experimento de data leakage (Act. 2; `leakage.csv`, `leakage_vecinos.csv`, `act3_leakage.png`)

Mismo modelo y mismas features; sólo cambia cómo se separan los píxeles.

**Píxeles dispersos** (las muestras de 4000 píxeles por imagen): por imagen Dice 0,890 · mezclado
0,889. Sin diferencia: entre píxeles al azar de una imagen de 1,7 M casi nunca hay un vecino de un
píxel de test en train, y el RF regularizado no memoriza.

**Bloques densos de píxeles vecinos** (6 bloques de 48×48 por imagen):

| Modelo | Por imagen | Mezclado | Inflación |
|---|---|---|---|
| RF elegido (hojas ≥ 5) | 0,846 | 0,912 | +0,07 |
| RF que memoriza (hojas de 1) | 0,847 | 0,926 | +0,08 |
| k-NN, k = 1 | 0,757 | 0,943 | **+0,19** |

Al mezclar píxeles contiguos, cada píxel de test tiene en train a sus vecinos inmediatos, con
features casi idénticas (los filtros miran ventanas de varios píxeles) y la misma etiqueta. El
modelo no necesita generalizar: le alcanza con recordar. Cuanto más memoriza, más se infla: k-NN
con k = 1 pasa de ser el peor a parecer el mejor. Además, train y test comparten la retina (misma
iluminación, calibre y criterio del anotador). Por eso el split se hace por imagen: es la única
forma de medir el desempeño sobre retinas nunca vistas, que es para lo que se usaría el modelo.

## Archivos

| Archivo | Contenido |
|---|---|
| `grilla_hiperparametros.csv` | AUC-PR, AUC-ROC y tiempos de cada configuración |
| `mejores_modelos.csv` | mejor configuración de cada familia con umbral, limpieza y métricas |
| `curva_umbral_*.csv`, `grilla_limpieza_*.csv` | selección de umbral y limpieza en validación |
| `seleccion_features.csv`, `importancias.csv`, `correlacion_spearman.csv` | selección y PCA |
| `no_supervisado.csv`, `curva_anotacion.csv`, `leakage.csv`, `leakage_vecinos.csv`, `knn_k_ampliado.csv` | resto de los experimentos |
| `trazos/<id>.png` | trazos pintados en napari (1 = vaso, 2 = fondo) |
| `mascaras/` | Random Forest en las 8 imágenes de validación: máscara final (Labels), TP/FP/FN (superposición y etiquetas), probabilidad y métricas |
| `act3_*.png` | figuras, incluidos los feature maps (`act3_feature_maps.png`) y los trazos (`act3_trazos.png`) |
| `modelos/ml_seg_{knn,svm,rf}.joblib` + `.json` | modelos entrenados con su configuración |
