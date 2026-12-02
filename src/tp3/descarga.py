"""Descarga y verificación de la base HRF (sitio oficial de la FAU, licencia CC-BY 4.0).

    asegurar_hrf()   descarga lo que falte, verifica los hashes y deja
                     data/HRF/raw/{images, manual1, mask, optic_disk_centers.xls}
    verificar_hrf()  compara cada archivo con los SHA-256 de data/manifest.csv

Los hashes de los archivos descargados se verifican antes de descomprimir, y los
de cada imagen y máscara después: así se garantiza que todos trabajan con la
misma base que se usó para el split y la Act. 1.
"""

import hashlib
import shutil
import urllib.request
import zipfile

import pandas as pd

from . import rutas

BASE_URL = "https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/"
ARCHIVOS = {
    # nombre: (sha256, tamaño en bytes)
    "all.zip": ("a914d02cda161b7f33f25d0397c276d50e9a6cbc705e9b364a54f0adafed57e4", 76317613),
    "optic_disk_centers.xls": ("70bfe95ce60ac386559b8d1c6953da99f2680ba6f629ea6026bc8bdd62140333", None),
}
CARPETA_ZIP = rutas.DATA / "HRF" / "zip"


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def descargar(nombre, destino, informar=print):
    """Descarga un archivo de la FAU y verifica su hash. No reemplaza uno válido."""
    esperado, tamano = ARCHIVOS[nombre]
    if destino.exists() and sha256(destino) == esperado:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(destino.suffix + ".parcial")
    texto = f" ({tamano / 1e6:.0f} MB)" if tamano else ""
    informar(f"Descargando {nombre}{texto} desde {BASE_URL} ...")
    pedido = urllib.request.Request(BASE_URL + nombre, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(pedido, timeout=60) as resp, open(temporal, "wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)
    obtenido = sha256(temporal)
    if obtenido != esperado:
        temporal.unlink()
        raise ValueError(f"{nombre}: el hash no coincide con el de la base usada en el TP "
                         f"(esperado {esperado[:12]}…, obtenido {obtenido[:12]}…).")
    temporal.replace(destino)
    return destino


def verificar_hrf():
    """Lista de problemas (vacía si las 45 imágenes, máscaras y FOV coinciden con el manifiesto)."""
    m = pd.read_csv(rutas.MANIFEST)
    problemas = []
    for _, fila in m.iterrows():
        for col_ruta, col_hash in (("archivo_imagen", "sha256_imagen"), ("archivo_gt", "sha256_gt"),
                                   ("archivo_fov", "sha256_fov")):
            ruta = rutas.RAIZ / fila[col_ruta]
            if not ruta.exists():
                problemas.append(f"falta {fila[col_ruta]}")
            elif sha256(ruta) != fila[col_hash]:
                problemas.append(f"distinto {fila[col_ruta]}")
    xls = rutas.HRF_DISCO_XLS
    if not xls.exists():
        problemas.append("falta data/HRF/raw/optic_disk_centers.xls")
    elif sha256(xls) != ARCHIVOS["optic_disk_centers.xls"][0]:
        problemas.append("distinto data/HRF/raw/optic_disk_centers.xls")
    return problemas


def asegurar_hrf(informar=print):
    """Deja HRF lista y verificada en data/HRF/raw, descargando sólo si hace falta."""
    problemas = verificar_hrf()
    if not problemas:
        informar("HRF: 45 imágenes, gold standard, FOV y centros del disco verificados.")
        return
    if any("optic_disk_centers" not in p for p in problemas):
        zip_path = descargar("all.zip", CARPETA_ZIP / "all.zip", informar)
        informar("Descomprimiendo all.zip en data/HRF/raw ...")
        with zipfile.ZipFile(zip_path) as z:
            for item in z.infolist():
                if item.is_dir():
                    continue
                # HRF contiene .JPG y .jpg. El manifiesto usa extensiones
                # minúsculas, también en Linux (Colab).
                destino = rutas.HRF_RAW / item.filename.lower()
                destino.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as origen, destino.open("wb") as salida:
                    shutil.copyfileobj(origen, salida)
    if any("optic_disk_centers" in p for p in verificar_hrf()):
        descargar("optic_disk_centers.xls", rutas.HRF_DISCO_XLS, informar)
    problemas = verificar_hrf()
    if problemas:
        raise ValueError("HRF no coincide con data/manifest.csv: " + "; ".join(problemas[:5]))
    informar("HRF descargada y verificada.")
