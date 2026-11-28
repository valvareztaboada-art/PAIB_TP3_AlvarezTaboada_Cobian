# Actividad 1 — Definición del problema y preparación de los datos

Base: HRF, subconjunto de segmentación (45 retinografías de 3504 × 2336 px; 15 sanas, 15 con
glaucoma, 15 con retinopatía diabética), con gold standard de vasos y máscara de FOV.
Datos: `pixi run datos`. Regenerar los análisis: `pixi run act1-analisis`, `pixi run preprocesar --forzar`, `pixi run act1-figuras`,
`pixi run act1-iluminacion`, `pixi run act1-preproceso-tp1`.

## Las dos tareas

| | Segmentación de vasos | Clasificación diagnóstica |
|---|---|---|
| Decisión | vaso / fondo | sano / glaucoma / retinopatía diabética |
| Unidad de muestra | píxel (ML) o parche (DL) dentro del FOV | imagen (= sujeto) |
| Referencia | gold standard de HRF | grupo del archivo (`_h`, `_g`, `_dr`) |
| Balance | ~1 píxel de vaso cada 9,6 de fondo | 15 / 15 / 15 |

## Decisiones de preprocesamiento (`config/preproceso.json`)

Orden: **canal → submuestreo → normalización en el FOV → relleno fuera del FOV**. Se submuestrea
antes de normalizar para que los percentiles se calculen sobre la imagen que ven los modelos.

### Canal: verde

Contraste vaso / fondo local (anillo entre 3 y 10 px del borde del vaso, a resolución nativa),
CNR = (μ_fondo − μ_vaso) / σ_fondo:

| Canal | CNR (media ± desvío, 45 imágenes) | Contraste relativo |
|---|---|---|
| Verde | **0,72 ± 0,16** | 0,187 |
| Gris (luminancia) | 0,42 ± 0,11 | 0,079 |
| Azul | 0,10 ± 0,13 | 0,031 |
| Rojo | 0,09 ± 0,08 | 0,013 |

El verde tiene el mayor CNR en las 45 imágenes (`act1_canales.png`). La hemoglobina absorbe
fuerte en el verde; el rojo está casi saturado y el azul tiene poca señal y mucho ruido.

**Relación con el pool de los TPs anteriores:** esas imágenes están en escala de grises, cuyo
contraste vascular es ~60 % del verde. Los modelos entrenados en verde verán en el pool un
contraste menor; la normalización por percentiles iguala el rango pero no la relación
vaso/fondo. Se tiene en cuenta como cambio de dominio en la Act. 8.

### Factor de submuestreo: ×2 (1752 × 1168 px)

Calibre de los vasos del gold standard (diámetro = 2 × distancia al fondo, sobre el esqueleto,
px nativos): percentil 5 = 2,7 px, mediana = 6,8 px; el 13,6 % del esqueleto corresponde a vasos
de ≤ 3 px (`calibre_por_imagen.csv`, `act1_calibres.png`).

Efecto de submuestrear el gold standard (fracción de área ≥ 0,5; media de 45 imágenes,
`submuestreo.csv`, `act1_submuestreo.png`, `act1_ejemplo.png`):

| Factor | Tamaño | Longitud de esqueleto conservada | Vasos ≤ 3 px conservados (media / peor) | Vasos 3–5 px | Fragmentación (mediana) |
|---|---|---|---|---|---|
| ×1 | 3504 × 2336 | 100 % | 100 % | 100 % | ×1,0 |
| **×2** | **1752 × 1168** | **99,0 %** | **98,4 % / 93,4 %** | **100 %** | **×1,9** |
| ×3 | 1168 × 779 | 95,2 % | 66,6 % / 43,9 % | 95,8 % | ×30,6 |
| ×4 | 876 × 584 | 93,4 % | 66,0 % / 44,2 % | 95,7 % | ×42,7 |

×2 es el mayor factor que conserva los vasos más finos: a ×3 se pierde un tercio de ellos (más de
la mitad en la peor imagen) y la red se corta en decenas de fragmentos. A ×2 un vaso de 3 px
nativos queda de ~1,5 px, en el límite de lo representable. Reduce 4 veces los píxeles, lo que
hace viable calcular feature maps y entrenar sobre parches.

Fragmentación = componentes conexas del gold standard submuestreado / nativas. Se reporta la
mediana porque el cociente se dispara en imágenes cuyo gold standard nativo tiene muy pocas
componentes (p. ej. 01_g: ×98 a factor 2).

### Gold standard y FOV

- Gold standard: fracción de vaso por píxel nuevo ≥ 0,5. A ×2 la fracción sólo vale 0, ¼, ½, ¾ o 1,
  por lo que un umbral de 0,3 da la misma máscara.
- FOV: vecino más cercano. **Fuera del FOV no se entrena ni se evalúa.** Para muestrear píxeles de
  entrenamiento se usa además una erosión de 3 px (se pierde el 1,0 % del FOV) para no aprender
  la respuesta de los filtros al borde del campo; las métricas usan el FOV sin erosionar.

### Normalización

Por imagen, dentro del FOV: percentiles 1 y 99 → 0 y 1, con recorte. Iguala ganancia e
iluminación global entre retinas sin que el disco óptico o píxeles saturados fijen la escala.
Fuera del FOV se copia el valor del píxel del FOV más cercano, para que los filtros no respondan
al borde negro del campo.

### Preprocesamiento del TP1: diagnóstico previo (`iluminacion.csv`, `act1_iluminacion.png`)

En el TP1 la retina con iluminación no uniforme (Retina6) se corrigió con corrección de fondo
(gaussiano grande, por resta) y CLAHE. Antes de probar esas correcciones se midió si HRF tiene el
problema que corrigen, con medidas que no dependen de la ganancia ni del offset (comparables entre
HRF y las retinas del TP1). El fondo se estima con un cierre en escala de grises (borra los vasos,
que son oscuros) y un gaussiano grande; centro = r < 0,35 R y periferia = 0,75–0,95 R del FOV.
`pixi run act1-iluminacion`.

| Medida (/ rango de la imagen) | HRF, mediana [P10–P90] | Retina1 del TP1 (referencia) | Retina6 del TP1 (iluminación no uniforme) |
|---|---|---|---|
| Desnivel de fondo centro − periferia | **0,29** [0,16–0,37] | 0,02 | 0,20 |
| Rango del fondo dentro del FOV (P95 − P5) | **0,63** [0,54–0,70] | 0,50 | 0,57 |

**HRF tiene un desnivel de iluminación (viñeteado: periferia más oscura) mayor que el de la Retina6
del TP1** en la mayoría de las imágenes. Ese diagnóstico es lo que justifica probar la corrección de
fondo, y CLAHE como corrección del contraste local. Las correcciones hacen lo que deben: la de fondo
lleva el desnivel de 0,29 a 0,02 (el nivel de la retina de referencia) y CLAHE lo baja a 0,20. En
cambio, ninguna iguala el contraste de los vasos entre periferia y centro (black-hat P90, mediana 0,86
en las cuatro variantes); esa medida depende de cuántos vasos hay en cada zona, así que no se compara
con los recortes del TP1. La pregunta que queda es si corregir el fondo mejora la segmentación:

### Preprocesamiento del TP1: no se aplica (`preproceso_tp1.csv`, `act1_preproceso_tp1.png`)

Se comparó en validación, con los mejores Random Forest y k-NN de la Act. 3 y **exactamente los
mismos píxeles** de entrenamiento y validación, la imagen base contra tres variantes con los
parámetros del TP1 (Retina6) llevados a la resolución de trabajo (×1,75): corrección de fondo con
gaussiano σ = 105 px por resta, CLAHE con mosaico de 112 px y límite 0,01, y ambas en ese orden.
`pixi run act1-preproceso-tp1`.

| Variante | RF AUC-PR | RF Dice | k-NN AUC-PR | k-NN Dice |
|---|---|---|---|---|
| **Sin preprocesamiento del TP1** | **0,846** | **0,770** | **0,823** | **0,755** |
| Corrección de fondo | 0,832 | 0,756 | 0,814 | 0,745 |
| CLAHE | 0,833 | 0,757 | 0,812 | 0,748 |
| Corrección de fondo + CLAHE | 0,820 | 0,750 | 0,802 | 0,740 |

Las tres variantes empeoran levemente y combinarlas empeora más, aunque la corrección de fondo sí
elimina el desnivel medido arriba. Interpretación (hipótesis, no verificada por separado): las features más importantes (LoG, DoG, Hessiana, gradiente; Act. 3) ya
son filtros pasa-banda que ignoran el fondo de variación lenta, y la normalización por percentiles
ya iguala el contraste global entre retinas, así que la corrección no agrega información; en cambio
puede introducir artefactos (el gaussiano grande se contamina con el disco óptico, muy brillante) y
CLAHE amplifica también el ruido y la textura fina del fondo, que se parece a vasos finos. Las imágenes de HRF son
de buena calidad: estas correcciones tienen sentido para las imágenes degradadas de la Act. 8
(donde se evalúa con y sin el preprocesamiento del TP1), no para entrenar.

## Desbalance de clases (resolución de trabajo, `desbalance.csv`, `act1_desbalance.png`)

| Grupo | Vaso dentro del FOV | Fondo por cada píxel de vaso |
|---|---|---|
| Sano | 11,57 % ± 1,10 | 7,7 |
| Glaucoma | 8,76 % ± 0,75 | 10,5 |
| Retinopatía diabética | 8,79 % ± 1,27 | 10,6 |
| **Todas** | **9,71 %** | **9,6** |

Por conjunto del split: train 9,75 %, validación 9,40 %, test 9,87 %: el desbalance es parecido en
los tres, así que la validación representa al test.

Consecuencias: la accuracy no sirve (todo-fondo da ~90 %); se usan Dice, IoU, sensibilidad y
especificidad dentro del FOV. El muestreo de píxeles para ML se balancea, y por eso el umbral del
mapa de probabilidad se elige en validación y no se fija en 0,5. La U-Net combina entropía
cruzada con Dice.

## Observación para la Act. 4: el calibre anotado difiere entre grupos

En las imágenes de sanos casi no hay vasos anotados de ≤ 3 px (1,4 % del esqueleto, contra
~20 % en glaucoma y retinopatía diabética) y el calibre mediano es mayor (8,6 px contra 5,7–6,0).
La diferencia aparece en el diámetro mínimo anotado, que depende más del criterio de anotación que
de la fisiología. Por eso la mayor proporción de vaso de los sanos (11,6 % contra 8,8 %) puede ser
en parte un efecto de la anotación: un clasificador que use la densidad vascular calculada sobre
el gold standard podría estar aprendiendo el estilo de anotación de cada grupo. Se contrasta en la
Act. 4 con los descriptores calculados sobre la segmentación predicha.

## Archivos

| Archivo | Contenido |
|---|---|
| `contraste_canales.csv` | medias, desvío del fondo local, CNR y contraste relativo por imagen y canal |
| `calibre_por_imagen.csv` | percentiles del diámetro y fracción por calibre, por imagen |
| `calibre_histograma.csv` | histograma de diámetros por grupo |
| `submuestreo.csv` | conservación por calibre, longitud, fragmentación y proporción de vaso por imagen, factor y umbral |
| `iluminacion.csv` | desnivel y rango del fondo y contraste vascular periferia/centro, por imagen y variante del TP1 (y Retina1/Retina6) |
| `preproceso_tp1.csv` | AUC-PR, Dice, sensibilidad y umbral por variante del TP1 y modelo |
| `desbalance.csv` | píxeles de FOV, vaso y fondo por imagen a la resolución de trabajo, con su conjunto y fold |
| `act1_*.png` | figuras |
