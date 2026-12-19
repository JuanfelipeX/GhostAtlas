"""Paso 2 — Descarga recortes Sentinel-2 L2A de la zona de estudio (solo la ventana, no la escena completa).

Uso:  python src/paso2_descargar_satelite.py
Salida: data/satellite/<zona>_<fecha>.tif  (bandas: blue, green, red, nir, swir16, scl)
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")


def cargar_config():
    return yaml.safe_load((ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))


def item_stac(cfg, item_id):
    url = f"{cfg['stac']['url']}/collections/{cfg['stac']['coleccion']}/items/{item_id}"
    return json.load(urllib.request.urlopen(url, timeout=60))


def descargar(cfg, item_id):
    item = item_stac(cfg, item_id)
    fecha = item["properties"]["datetime"][:10]
    res = cfg["resolucion_m"]
    salida = ROOT / cfg["salida"] / f"{cfg['zona']['nombre'].lower().replace(' ', '_')}_{fecha}.tif"
    if salida.exists():
        print(f"  ya existe {salida.relative_to(ROOT)}")
        return salida

    capas, perfil = [], None
    for nombre in cfg["bandas"] + ["scl"]:
        asset = item["assets"][nombre]
        rb = (asset.get("raster:bands") or [{}])[0]
        escala, offset = rb.get("scale"), rb.get("offset") or 0.0
        with rasterio.open(asset["href"]) as src:
            bounds = transform_bounds("EPSG:4326", src.crs, *cfg["zona"]["bbox"])
            ventana = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            ancho = int(round((bounds[2] - bounds[0]) / res))
            alto = int(round((bounds[3] - bounds[1]) / res))
            resamp = Resampling.nearest if nombre == "scl" else Resampling.average
            datos = src.read(1, window=ventana, out_shape=(alto, ancho), resampling=resamp, boundless=True, fill_value=0)
            if perfil is None:
                t = src.window_transform(ventana)
                transform = t * t.scale(ventana.width / ancho, ventana.height / alto)
                perfil = dict(driver="GTiff", width=ancho, height=alto, count=len(cfg["bandas"]) + 1, dtype="int16",
                              crs=src.crs, transform=transform, compress="deflate", predictor=2, tiled=True, nodata=-9999)
        if nombre == "scl":
            capas.append(datos.astype(np.int16))
        else:
            # reflectancia armonizada: DN*escala + offset (baseline 04.00 trae offset -0.1)
            refl = datos.astype(np.float32) * escala + offset
            refl = np.where(datos == 0, -9999, np.round(refl * 10000)).astype(np.int16)
            capas.append(refl)
        print(f"  {fecha} {nombre:7s} escala={escala} offset={offset}")

    salida.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(salida, "w", **perfil) as dst:
        for i, (nombre, capa) in enumerate(zip(cfg["bandas"] + ["scl"], capas), start=1):
            dst.write(capa, i)
            dst.set_band_description(i, nombre)
        dst.update_tags(item_id=item_id, fecha=fecha, nube_escena=item["properties"].get("eo:cloud_cover"),
                        unidades="reflectancia x 10000 (scl: clase)")
    print(f"  -> {salida.relative_to(ROOT)}  ({salida.stat().st_size / 1e6:.1f} MB)")
    return salida


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = cargar_config()
    for etiqueta, item_id in cfg["escenas"].items():
        print(f"[{etiqueta}] {item_id}")
        descargar(cfg, item_id)
