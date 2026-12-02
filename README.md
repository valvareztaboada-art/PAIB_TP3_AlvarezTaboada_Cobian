# TP3 · Clasificación y segmentación de bioimágenes: del Machine Learning clásico a la familia U-Net

**Autores:** Victoria Sol Álvarez Taboada y Tomás Cobián
**Asignatura:** 16.85 — Procesamiento Avanzado de Imágenes en Biología y Biomedicina, 2.º cuatrimestre de 2026
**Profesor:** Roberto Sebastián Tomás

## Objetivo

Segmentar vasos y clasificar retinas (sana / glaucoma / retinopatía diabética) en la base HRF con
ML clásico y con Deep Learning, usando el mismo split, el mismo preprocesamiento y las mismas
métricas para ambos enfoques.

## Datos

Base HRF (High-Resolution Fundus Image Database), subconjunto de segmentación: 45 retinografías
de 3504 × 2336 px (15 sanas, 15 con glaucoma y 15 con retinopatía diabética), con segmentación
manual de vasos y máscara de FOV. Se usa además el archivo de centros del disco óptico marcados
por dos expertos que publica la misma base.

> Budai A., Bock R., Maier A., Hornegger J., Michelson G. *Robust Vessel Segmentation in Fundus
> Images*. International Journal of Biomedical Imaging, 2013. Licencia CC-BY 4.0.

Los datos no se incluyen en el repositorio: se descargan del sitio oficial con un comando (ver
abajo). `data/manifest.csv` registra el SHA-256 de cada imagen, gold standard y FOV, y la descarga
se verifica contra esos valores para garantizar que se trabaja con la misma base.

Las retinas de los TPs anteriores (`data/pool/`, 13 imágenes con sus hashes en `manifest.json`) no
se usan para entrenar: son un conjunto externo para evaluar robustez frente a degradaciones.

## Puesta en marcha

```powershell
pixi install
pixi run datos         # descarga HRF (~76 MB), la verifica y genera las imágenes preprocesadas
pixi run widget        # abre napari con el widget del TP3
```

`pixi run datos` saltea lo que ya esté y sea correcto: la segunda vez sólo verifica.

Las imágenes preprocesadas (`data/procesado/`) no se versionan: se generan a partir de HRF y de
`config/preproceso.json`. Cada imagen que falte, o que se haya generado con otra configuración, se
regenera sola al pedirla (desde el widget o con `tp3.preproceso.cargar_preprocesada`), así que
nunca se trabaja con una versión desactualizada.

## Reproducir los análisis

```powershell
pixi run test                   # pruebas automatizadas
pixi run check-tp3              # entorno y módulos del proyecto
pixi run splits                 # Act. 2: config/splits.json (semilla 42), tabla y figura del split
pixi run act1-analisis          # Act. 1: contraste por canal, calibre y submuestreo -> resultados/act1/
pixi run preprocesar --forzar   # regenera todas las imágenes preprocesadas y desbalance.csv
pixi run act1-figuras           # figuras de la Act. 1 -> resultados/act1/
pixi run lineas-base            # líneas de base sin aprendizaje en validación -> resultados/
pixi run act3-muestras          # Act. 3: features y muestras de píxeles de train y validación (~3 min)
pixi run act3-modelos           # Act. 3: grilla k-NN / SVM / RF, umbral y limpieza en validación (~25 min)
pixi run act3-seleccion         # Act. 3: selección de features y PCA
pixi run act3-no-supervisado    # Act. 3: k-means y GMM como referencia
pixi run act3-anotacion         # Act. 3 y 2: curva de anotación y experimento de leakage
pixi run act2-leakage-vecinos   # Act. 2: leakage con bloques de píxeles vecinos
pixi run act3-figuras           # figuras de la Act. 3 -> resultados/act3/
pixi run act3-trazos            # Act. 3: k-NN / SVM / RF entrenados con los trazos guardados
pixi run act1-preproceso-tp1    # Act. 1: ¿conviene la corrección de fondo / CLAHE del TP1? (~15 min)
pixi run act1-iluminacion       # Act. 1: desnivel de iluminación de HRF vs las retinas del TP1
pixi run landmarks              # Act. 4: disco (expertos) y fóvea propuesta -> config/landmarks.csv
pixi run act4-mascaras          # Act. 4: máscaras de vasos predichas fuera de fold (~40 min)
pixi run act4-descriptores      # Act. 4: descriptores vasculares (GT y predichos) y de textura por ROI
pixi run act4-clasificacion     # Act. 4: k-NN / SVM / RF con CV anidada, importancia, modelos finales
```

`pixi run manifest` rehace `data/manifest.csv` a partir de los archivos presentes; sólo tiene
sentido si cambia la base, porque es la referencia contra la que se verifica la descarga.

## Preprocesamiento (Act. 1)

Las decisiones y los números que las justifican están en
[`resultados/act1/resumen.md`](resultados/act1/resumen.md); los parámetros vigentes, en
`config/preproceso.json`.

## División de los datos y leakage (Act. 2)

Decisiones, tabla por imagen, figura y experimentos de leakage en
[`resultados/act2/resumen.md`](resultados/act2/resumen.md).

## Segmentación con ML clásico (Act. 3)

Resultados, decisiones y respuestas a las preguntas de la consigna en
[`resultados/act3/resumen.md`](resultados/act3/resumen.md). Los modelos entrenados están en
`modelos/ml_seg_{knn,svm,rf}.joblib`, cada uno con un `.json` que registra hiperparámetros,
features, umbral, limpieza, hashes del split y del preprocesamiento y métricas de validación.

## Clasificación con ML clásico (Act. 4)

ROIs, descriptores, comparación gold standard vs segmentación predicha, validación cruzada anidada
y discusión en [`resultados/act4/resumen.md`](resultados/act4/resumen.md). El disco óptico y la fóvea
de cada imagen (revisados a mano) están en `config/landmarks.csv`; los clasificadores finales, en
`modelos/ml_clf_{knn,svm,rf}`.

## Registro de experimentos

`resultados/resultados_tp3.csv` acumula una fila por experimento × imagen evaluada, más filas
`AGREGADO` con la media y el desvío entre imágenes (todas y por grupo diagnóstico). Tiene las
columnas que pide la consigna: base, imagen, grupo y versión; tarea, enfoque y unidad de muestra;
clases y muestras por clase; split y semilla; preprocesamiento; features, escalado, selección y
PCA; modelo e hiperparámetros; campos de Deep Learning; tratamiento del desbalance; umbral y
postproceso; métricas; tiempos y hardware; observaciones. Los valores compuestos se guardan como
JSON. El `experimento_id` es un hash de la configuración: el mismo experimento repetido tiene el
mismo id.

Las métricas de segmentación se calculan dentro del FOV y por imagen (`src/tp3/metricas.py`); el
umbral y la limpieza morfológica se eligen en validación (`src/tp3/postproceso.py`), igual para
ML clásico y Deep Learning.

## Widget

Un único visor de napari. El panel lateral agrupa las herramientas por la tarea que resuelven, en
solapas con secciones plegables:

| Solapa | Secciones |
|---|---|
| Datos | Base HRF · Disco óptico y fóvea · Pool de retinas (conjunto externo) · ROIs de medición |
| Calidad | Medición en ROIs · Diagnóstico de ruido y artefactos · Estimación de ruido · Métricas de calidad antes/después |
| Preproceso | Escala de grises y recorte · Reducción de ruido · Deconvolución · Artefactos periódicos (notch) · Corrección de fondo · Realce · Degradaciones controladas |
| Descriptores | Descriptores por ROI (intensidad, forma, estructura vascular, LBP, Gabor, Wavelet, multiescala, puntos de interés, radiómica) · Segmentación vascular asistida (Frangi) · Feature maps por píxel · Descriptores por imagen HRF |
| Segmentar | ML clásico: aplicar un modelo, entrenar y comparar, entrenar con trazos · Deep Learning (U-Net) |
| Clasificar | ML clásico (k-NN, SVM, Random Forest) · Deep Learning (CNN) |
| Resultados | Registro del pipeline y CSV · Archivos de resultados · Comparación ML vs DL · Robustez frente a degradaciones |

El visor abre vacío y todas las herramientas trabajan sobre las capas cargadas (imágenes HRF, el
pool o resultados intermedios), con ROIs como capas Shapes o Labels. Debajo del visor queda fijo
el informe de texto de cada operación.

- Calidad y preprocesamiento registran en `resultados/tp1/`.
- Cada medición de descriptores guardada agrega una fila al CSV de su familia en
  `resultados/descriptores/` y un registro con la imagen, la ROI y los parámetros efectivos que
  permite repetirla (`tp2.engine.replay`).

## División de los datos

La división se hace por imagen completa (cada imagen es un sujeto distinto): ningún píxel ni
parche de una imagen de validación o test se usa para entrenar. `config/splits.json` es el único
archivo de división y lo usan tanto los modelos clásicos como los de Deep Learning.

| Conjunto | Imágenes | Uso |
|---|---|---|
| Test | 9 (3 por grupo) | Evaluación final, una sola vez |
| Desarrollo | 36, en 5 folds estratificados por grupo | Validación cruzada en clasificación |
| ↳ Entrenamiento de segmentación | 28 (folds 1–4) | Entrenamiento |
| ↳ Validación de segmentación | 8 (fold 0) | Hiperparámetros, umbral, postproceso, época de parada |

El archivo también fija subconjuntos anidados de 3, 6 y 10 imágenes de entrenamiento para el
análisis de eficiencia en datos.

## Estructura

| Ruta | Contenido |
|---|---|
| `widget_tp3.py` | Lanzador del widget |
| `src/tp1/core.py` | Funciones de calidad y preprocesamiento del TP1 (diagnóstico, filtrado, restauración, fondo, realce, métricas) |
| `src/tp1/ui.py` | Bloques de interfaz de calidad y preprocesamiento |
| `src/tp2/` | Descriptores del TP2 (medidas, estructura vascular, textura, multiescala, puntos, radiómica), guardado reproducible y su interfaz (`ui.py`) |
| `data/pool/` | Retinas de los TPs anteriores (conjunto externo) |
| `src/tp3/datos.py` | Carga de HRF, grupos diagnósticos y centros del disco óptico |
| `src/tp3/splits.py` | División por imagen y su validación |
| `src/tp3/preproceso.py` | Preprocesamiento común y caché de imágenes preprocesadas |
| `src/tp3/metricas.py`, `postproceso.py`, `registro.py`, `descriptores.py` | Métricas, umbral y limpieza, CSV de experimentos y estructura vascular, compartidos por ML y DL |
| `src/tp3/landmarks.py`, `rois.py`, `descriptores_imagen.py` | Disco y fóvea, ROIs peripapilar / macular / periferia y vector de descriptores por imagen |
| `src/tp3/ml/` | ML clásico: feature maps (`features.py`), muestreo de píxeles, modelos de segmentación, selección de features, evaluación, máscaras fuera de fold y clasificación por imagen |
| `src/tp3/dl/` | Deep Learning: dataset de parches, U-Net, CNN, entrenamiento e inferencia |
| `src/tp3/ui/` | Ventana con solapas por función (`ventana.py`) y secciones plegables (`secciones.py`) |
| `scripts/` | Pasos del pipeline, numerados |
| `config/` | División de los datos, parámetros de preprocesamiento y disco/fóvea de cada imagen |
| `modelos/` | Pesos entrenados y su configuración |
| `resultados/` | CSV acumulativo de experimentos y figuras |
| `tests/` | Pruebas automatizadas |

## Entorno

Python 3.10 con napari 0.5, PySide6, scikit-learn y PyTorch, fijado en `pixi.toml` / `pixi.lock`.

- `pyradiomics` sólo publica binarios hasta Python 3.9 y no puede instalarse en este entorno.
  La GLCM se calcula con una implementación propia con las mismas definiciones (discretización
  fija, matriz simétrica, desplazamientos con distancia de Chebyshev d, promedio por dirección),
  que reproduce los valores de PyRadiomics 3.1.0 con error relativo < 1e-12. Las familias GLRLM,
  GLSZM, GLDM y NGTDM quedan sin calcular (NaN).
- Los modelos de Deep Learning se entrenan con GPU fuera del widget; el widget carga los pesos
  para la inferencia.

## Actividades 5 a 8

El cuaderno `notebooks/Entrenar_TP3_Colab.ipynb` prepara HRF y entrena las variantes
sobre el conjunto de desarrollo con GPU. El ZIP que exporta incluye pesos `.pt`,
configuración `.json`, curvas y resultados de validación. La tarea
`pixi run act7-8-evaluar` realiza la evaluación final con esos archivos en el
repositorio local.
El paquete contiene los RF de 3, 6 y 10 imágenes, calibrados en validación.
`pixi run act7-preparar-rf` verifica los archivos o los regenera usando sólo
train y validación.

Napari carga los pesos entrenados desde **Segmentar → Deep Learning (U-Net)** y
**Clasificar → Deep Learning (CNN)**. Las secciones de **Resultados** muestran
overlays, mapas de incertidumbre, comparación cuantitativa y predicciones en el
pool del TP1. Las decisiones metodológicas están en
`resultados/ACT5_A_8_METODO.md`.
