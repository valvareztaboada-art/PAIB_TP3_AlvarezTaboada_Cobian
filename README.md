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

Los datos no se incluyen en el repositorio. Para descargarlos:

```powershell
curl -L -o all.zip https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/all.zip
mkdir data/HRF/raw
tar -xf all.zip -C data/HRF/raw            # crea images/, manual1/ y mask/
curl -L -o data/HRF/raw/optic_disk_centers.xls https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/optic_disk_centers.xls
```

`data/manifest.csv` registra el SHA-256 de cada archivo, de modo que se puede comprobar que se
trabaja con la misma base.

Las retinas de los TPs anteriores (`data/pool/`, 13 imágenes con sus hashes en `manifest.json`) no
se usan para entrenar: son un conjunto externo para evaluar robustez frente a degradaciones.

## Reproducción

```powershell
pixi install
pixi run check-tp3     # verifica el entorno y los módulos del proyecto
pixi run manifest      # verifica las 45 imágenes y escribe data/manifest.csv
pixi run splits        # escribe config/splits.json (semilla 42)
pixi run act1-analisis # contraste por canal, calibre y efecto del submuestreo -> resultados/act1/
pixi run preprocesar   # imágenes preprocesadas según config/preproceso.json -> data/procesado/
pixi run act1-figuras  # figuras de la Act. 1 -> resultados/act1/
pixi run test
pixi run widget        # abre napari con el widget del TP3
```

`data/procesado/` no se versiona: `pixi run preprocesar` la regenera idéntica a partir de HRF y de
`config/preproceso.json`, y los modelos verifican que la caché corresponda a esa configuración.

## Preprocesamiento (Act. 1)

Las decisiones y los números que las justifican están en
[`resultados/act1/resumen.md`](resultados/act1/resumen.md); los parámetros vigentes, en
`config/preproceso.json`.

## Widget

Un único visor de napari. El panel lateral agrupa las herramientas por la tarea que resuelven, en
solapas con secciones plegables:

| Solapa | Secciones |
|---|---|
| Datos | Base HRF · Pool de retinas (conjunto externo) · ROIs de medición |
| Calidad | Medición en ROIs · Diagnóstico de ruido y artefactos · Estimación de ruido · Métricas de calidad antes/después |
| Preproceso | Escala de grises y recorte · Reducción de ruido · Deconvolución · Artefactos periódicos (notch) · Corrección de fondo · Realce · Degradaciones controladas |
| Descriptores | Descriptores por ROI (intensidad, forma, estructura vascular, LBP, Gabor, Wavelet, multiescala, puntos de interés, radiómica) · Segmentación vascular asistida (Frangi) · Feature maps por píxel · Descriptores por imagen HRF |
| Segmentar | ML clásico (k-NN, SVM, Random Forest) · Deep Learning (U-Net) |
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
| `src/tp3/ml/` | ML clásico: feature maps, muestreo, segmentación y clasificación |
| `src/tp3/dl/` | Deep Learning: dataset de parches, U-Net, CNN, entrenamiento e inferencia |
| `src/tp3/ui/` | Ventana con solapas por función (`ventana.py`) y secciones plegables (`secciones.py`) |
| `scripts/` | Pasos del pipeline, numerados |
| `config/` | División de los datos y parámetros de preprocesamiento |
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
