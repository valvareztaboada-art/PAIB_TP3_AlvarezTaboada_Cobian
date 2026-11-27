"""Act. 3: entrenar k-NN, SVM y RF con los trazos guardados (sin abrir napari).

Lee los PNG de trazos (1 = vaso, 2 = fondo) de resultados/act3/<carpeta>/, entrena los
tres modelos con una submuestra balanceada de esos píxeles, los evalúa en la muestra
natural de validación, los compara con el mismo modelo entrenado con la máscara completa
y los registra en resultados/resultados_tp3.csv. Es lo mismo que el botón del widget.

Uso: pixi run act3-trazos                                 (resultados/act3/trazos/)
     pixi run act3-trazos trazos_primer_intento           (otra carpeta de trazos)
"""
import _path  # noqa: F401

import sys

from tp3 import rutas
from tp3.ui.ml_seg import entrenar_con_trazos

nombre = sys.argv[1] if len(sys.argv) > 1 else "trazos"
print(entrenar_con_trazos(carpeta=rutas.RESULTADOS / "act3" / nombre, progreso=lambda m: print(f"  {m}", flush=True)))
