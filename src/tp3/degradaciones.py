"""Degradaciones controladas en intensidad [0, 1] y correcciones del TP1."""
import numpy as np
from scipy import ndimage as ndi

from tp1 import core
from tp3.preproceso import rellenar_fuera_fov

# Escala aproximada por distancia disco–fóvea: (370 * 2.41 / 2) / 265.
ESCALA = 1.7
PARAMETROS = {
    "gaussiano": {"sigma": 7.2 / 255},
    "impulsivo": {"fraccion": 0.008},
    "periodico": {"periodo": 23 * ESCALA, "amplitud": 0.045},
    "desenfoque": {"sigma": 1.75 * ESCALA},
    "iluminacion": {"relacion_borde_centro": 0.72},
}
CORRECCIONES = {
    "gaussiano": {"metodo": "variación total", "peso": 0.04},
    "impulsivo": {"metodo": "mediana", "ventana": 5},
    "periodico": {"metodo": "notch gaussiano", "radio_fft": 5.0},
    "desenfoque": {"metodo": "Wiener", "balance": 0.1},
    "iluminacion": {"metodo": "resta de fondo + CLAHE", "sigma": 60 * ESCALA,
                    "mosaico": round(64 * ESCALA), "contraste": 0.01},
}


def degradar(img, tipo, rng, fuerza=1.0, **ajustes):
    """Aplica una degradación. fuerza=1 corresponde al protocolo de evaluación."""
    p = {**PARAMETROS[tipo], **ajustes}
    if tipo == "gaussiano":
        salida = img + rng.normal(0, fuerza * p["sigma"], img.shape)
    elif tipo == "impulsivo":
        azar = rng.random(img.shape)
        mitad = fuerza * p["fraccion"] / 2
        salida = np.where(azar < mitad, 0., np.where(azar < 2 * mitad, 1., img))
    elif tipo == "periodico":
        x = np.arange(img.shape[1])
        fase = rng.uniform(0, 2*np.pi)
        salida = img + fuerza * p["amplitud"] * np.sin(2*np.pi*x/p["periodo"] + fase)
    elif tipo == "desenfoque":
        salida = ndi.gaussian_filter(img, p["sigma"] * fuerza, mode="reflect")
    else:
        y, x = np.ogrid[-1:1:complex(img.shape[0]), -1:1:complex(img.shape[1])]
        radio2 = np.minimum(x*x + y*y, 1)
        salida = img * (1 - fuerza * (1 - p["relacion_borde_centro"]) * radio2)
    return np.clip(salida, 0, 1).astype(np.float32)


def corregir(img, tipo, fov):
    """Usa el tipo de perturbación conocido, sin consultar la referencia."""
    img = rellenar_fuera_fov(img, fov)
    p = CORRECCIONES[tipo]
    if tipo == "gaussiano":
        salida = core.filtro_tv(img, peso=p["peso"], escala=1.0)
    elif tipo == "impulsivo":
        salida = core.filtro_mediana(img, ventana=p["ventana"])
    elif tipo == "periodico":
        h, w = img.shape
        desplazamiento = round(w / PARAMETROS[tipo]["periodo"])
        picos = [{"fila": h // 2, "columna": w // 2 + desplazamiento}]
        salida, _ = core.aplicar_notch(img, core.mascara_notch(img.shape, picos, radio=p["radio_fft"]))
    elif tipo == "desenfoque":
        psf = core.psf_gaussiana(PARAMETROS[tipo]["sigma"])
        salida, _ = core.deconvolucion_wiener(img, psf, balance=p["balance"], escala=1.0)
    else:
        fondo, _ = core.fondo_kernel_grande(img, sigma=p["sigma"])
        salida = core.realce_clahe(np.clip(fondo, 0, 1), p["mosaico"], p["contraste"])
    return rellenar_fuera_fov(np.clip(salida, 0, 1).astype(np.float32), fov)
