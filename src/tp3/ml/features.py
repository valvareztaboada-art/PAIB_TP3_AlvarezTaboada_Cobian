"""Stack de feature maps por píxel (Act. 3), sobre la imagen preprocesada (verde, ×2, [0, 1]).

Reutiliza las funciones del TP2 (tp2.texture.multiscale, tp2.texture.gabor_bank)
y agrega gradiente, Hessiana, Frangi, LBP y estadísticos locales. Las escalas están
en px de la resolución de trabajo y cubren los calibres medidos en la Act. 1
(vasos de ~1,5 a ~10 px a ×2):

    familia        mapas                                         por qué
    intensidad     1                                             los vasos son oscuros
    gauss          σ = 1, 2, 4, 8                                contexto a varias escalas
    log, dog       σ = 1, 2, 4, 8                                respuesta a estructuras de ese ancho
    gradiente      |∇(G_σ * I)|, σ = 1, 2, 4                     bordes de los vasos
    gabor          λ = 4, 8, 16 px × 0°, 45°, 90°, 135° + máximo  estructuras alargadas orientadas;
                   sobre orientaciones por λ                     el máximo es invariante a la rotación
    hessiana       autovalor mayor, σ = 1, 2, 3                  curvatura transversal al vaso
    frangi         σ = 1, 2, 3                                   vesselness (línea de base de Act. 2)
    lbp            (8,1) y (16,2) uniformes, media local 5×5     textura local; el código LBP es
                                                                 categórico, por eso se promedia
    local          media y desvío en ventanas de 5 y 11 px       contraste local

Total: 41 mapas. calcular_stack devuelve (stack float32 H×W×F, nombres).
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import hessian_matrix, hessian_matrix_eigvals, local_binary_pattern
from skimage.filters import frangi

from tp2 import texture

SIGMAS_MULTIESCALA = (1, 2, 4, 8)
SIGMAS_GRADIENTE = (1, 2, 4)
LAMBDAS_GABOR = (4, 8, 16)
ANGULOS_GABOR = (0, 45, 90, 135)
SIGMAS_HESSIANA = (1, 2, 3)
LBP = ((8, 1), (16, 2))
VENTANAS = (5, 11)


def nombres_features():
    n = ["intensidad"]
    n += [f"{t}_s{s}" for s in SIGMAS_MULTIESCALA for t in ("gauss", "log", "dog")]
    n += [f"gradiente_s{s}" for s in SIGMAS_GRADIENTE]
    n += [f"gabor_l{l}_a{a}" for l in LAMBDAS_GABOR for a in ANGULOS_GABOR]
    n += [f"gabor_l{l}_max" for l in LAMBDAS_GABOR]
    n += [f"hessiana_s{s}" for s in SIGMAS_HESSIANA]
    n += ["frangi"]
    n += [f"lbp_p{p}_r{r}" for p, r in LBP]
    n += [f"{e}_w{w}" for w in VENTANAS for e in ("media", "desvio")]
    return n


def familia(nombre):
    """'gabor_l8_a45' -> 'gabor'; sirve para agrupar importancias."""
    return nombre.split("_")[0]


def calcular_stack(img, fov):
    """Feature maps de una imagen preprocesada. Devuelve (H×W×41 float32, nombres)."""
    img = np.asarray(img, np.float64)
    fov = np.asarray(fov, bool)
    mapas = [img]
    # Gauss, LoG normalizado por σ² y DoG (k = 2^(1/3)) del TP2
    _, ms, _ = texture.multiscale(img, fov, sigmas=SIGMAS_MULTIESCALA)
    for s in SIGMAS_MULTIESCALA:
        mapas += [ms[f"Gauss_s{s:g}"], ms[f"LoG_s{s:g}"], ms[f"DoG_s{s:g}"]]
    mapas += [ndi.gaussian_gradient_magnitude(img, s) for s in SIGMAS_GRADIENTE]
    # Banco de Gabor del TP2 (espera la escala 0-255; devuelve magnitudes)
    _, gb, _ = texture.gabor_bank(img * 255, fov, wavelengths=LAMBDAS_GABOR, angles=ANGULOS_GABOR)
    for l in LAMBDAS_GABOR:
        mapas += [gb[f"gabor_l{l:g}_a{a:g}"] for a in ANGULOS_GABOR]
    for l in LAMBDAS_GABOR:
        mapas.append(np.max([gb[f"gabor_l{l:g}_a{a:g}"] for a in ANGULOS_GABOR], axis=0))
    # Autovalor de mayor módulo de la Hessiana (positivo en vasos oscuros), normalizado por σ²
    for s in SIGMAS_HESSIANA:
        l1, _ = hessian_matrix_eigvals(hessian_matrix(img, s, order="rc", use_gaussian_derivatives=True))
        mapas.append(s * s * l1)
    mapas.append(frangi(img, sigmas=SIGMAS_HESSIANA, black_ridges=True, mode="reflect"))
    img8 = np.round(img * 255).astype(np.uint8)  # LBP sobre enteros: comparaciones estables
    for p, r in LBP:
        codigos = local_binary_pattern(img8, p, r, method="uniform")
        mapas.append(ndi.uniform_filter(codigos / (p + 1), 5))
    for w in VENTANAS:
        media = ndi.uniform_filter(img, w)
        mapas += [media, np.sqrt(np.maximum(ndi.uniform_filter(img * img, w) - media * media, 0))]
    stack = np.stack(mapas, axis=-1).astype(np.float32)
    nombres = nombres_features()
    assert stack.shape[-1] == len(nombres), (stack.shape, len(nombres))
    return stack, nombres
