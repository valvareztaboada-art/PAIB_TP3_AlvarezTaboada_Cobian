"""Comprueba que el entorno y los módulos del proyecto importen sin abrir napari."""
import _path  # noqa: F401
import importlib

modulos = [
    "numpy", "scipy", "skimage", "sklearn", "pandas", "pywt", "cv2", "torch", "torchvision",
    "napari", "magicgui", "xlrd",
    "tp1.core", "tp2.texture", "tp2.structure", "tp2.measure", "tp2.radiomics", "tp2.ui",
    "tp3.datos", "tp3.splits", "tp3.preproceso", "tp3.exploracion", "tp3.metricas", "tp3.postproceso", "tp3.registro", "tp3.descriptores", "tp3.descarga", "tp3.ui.ventana", "tp3.ui.base_hrf", "tp3.ui.ml_seg", "tp3.ui.landmarks_ui", "tp3.landmarks", "tp3.ml.features", "tp3.ml.muestreo", "tp3.ml.segmentacion", "tp3.ml.seleccion", "tp3.ml.evaluacion", "tp3.rois", "tp3.descriptores_imagen", "tp3.ml.mascaras_oof", "tp3.ml.clasificacion", "tp3.ui.clasificacion_ui",
]
fallas = []
for m in modulos:
    try:
        mod = importlib.import_module(m)
        print(f"OK   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        fallas.append(m)
        print(f"FALLA {m}: {e}")
from tp2.radiomics import PYRADIOMICS
print("PyRadiomics:", "sí" if PYRADIOMICS else "no (GLCM propia equivalente; demás familias = NaN)")
import torch
print("CUDA disponible:", torch.cuda.is_available())
raise SystemExit(1 if fallas else 0)
