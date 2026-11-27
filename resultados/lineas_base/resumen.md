# Líneas de base de segmentación (sin aprendizaje)

Evaluadas en el conjunto de **validación** (8 imágenes; el test no se usa), a la resolución de
trabajo (×2), dentro del FOV. Regenerar: `pixi run lineas-base`. Filas completas en
`resultados/resultados_tp3.csv` (`enfoque = referencia sin aprendizaje`).

| Método | Dice | Sensibilidad | Especificidad | Accuracy | AUC-PR |
|---|---|---|---|---|---|
| Todo fondo | 0,000 | 0,000 | 1,000 | **0,906** | – |
| Frangi (umbral y limpieza elegidos en train) | **0,592 ± 0,089** | 0,493 | 0,984 | **0,938** | 0,526 |

Por grupo (Frangi, Dice): glaucoma 0,685 · sano 0,618 · retinopatía diabética 0,504.

## Lo que muestran

- **La accuracy no sirve para este problema.** Predecir todo fondo ya da 90,6 % porque ~9,4 % del
  FOV es vaso. Frangi, que encuentra la mitad de los vasos, sube la accuracy sólo 3 puntos mientras
  el Dice pasa de 0 a 0,59. Por eso se reportan Dice, IoU, sensibilidad y especificidad.
- **Piso para los modelos.** Un filtro de vasos clásico, sin aprendizaje, llega a Dice 0,59 en
  validación; los modelos de ML y DL tienen que superarlo para justificar el entrenamiento.
- **Estructura.** Frangi da una longitud de esqueleto parecida a la del gold standard (+10 %), pero
  ~3,7 veces más bifurcaciones y ~5 veces más extremos (error relativo medio +2,7 y +4,1): la red
  sale fragmentada y con ramas espurias, y el calibre queda un 33 % por debajo. Un Dice razonable
  no garantiza una estructura vascular correcta.
- **La retinopatía diabética es la más difícil** (Dice 0,50): las lesiones (hemorragias,
  microaneurismas) también son estructuras oscuras y el filtro las confunde con vasos.

## Configuración de Frangi

Filtro de Frangi para estructuras oscuras sobre el canal verde preprocesado, σ = 1, 2 y 3 px
(vasos de ~2 a ~10 px de diámetro a ×2, según el calibre medido en la Act. 1). La respuesta se
divide por su percentil 99,5 dentro del FOV y se recorta a [0, 1]. Umbral (0,123) y limpieza
(cierre de radio 1, objetos de menos de 30 px eliminados) elegidos maximizando el Dice medio en
las 28 imágenes de entrenamiento: `frangi_curva_umbral_train.csv`, `frangi_grilla_limpieza_train.csv`.
