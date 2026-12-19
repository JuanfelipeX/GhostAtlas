"""Prueba rápida de los tres motores sin abrir la interfaz.

Ejecutar:  python smoke_test.py
Usa la imagen de ejemplo que trae Ultralytics y un GeoTIFF sintético cerca de Bogotá.
"""
import json
from pathlib import Path

import numpy as np
import ultralytics
from PIL import Image

import geo_engine
import report_engine
import vision_engine

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# 1. Visión: imagen completa vs tiling
bus = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
img = np.array(Image.open(bus).convert("RGB"))
for kw in [{}, {"use_tiling": True, "tile_size": 480}]:
    r = vision_engine.detect_people(img, **kw)
    print("visión", kw or "completa", "->", r["count"], "detecciones",
          [(d["confidence"], d["tier"], d["source"]) for d in r["detections"]])

# 2. Geo: GeoTIFF sintético en MAGNA-SIRGAS / Colombia Bogotá (EPSG:3116)
import rasterio
from rasterio.transform import from_origin

tif = OUT / "synthetic.tif"
with rasterio.open(tif, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=3,
                   dtype="uint8", crs="EPSG:3116",
                   transform=from_origin(1000000, 1010000, 0.05, 0.05)) as dst:
    dst.write(np.moveaxis(img, -1, 0))
image, georef = geo_engine.load_image(tif.read_bytes(), tif.name)
vis = vision_engine.detect_people(image)
geo = geo_engine.map_detections(vis["detections"], georef, vis["meta"]["image_size"])
print("geo", geo["method"], geo["crs"], geo["features"][:2])

# 3. Informe
rep = report_engine.generate_report(vis["detections"], geo, {"filename": tif.name, **vis["meta"]})
(OUT / "informe.md").write_text(report_engine.report_markdown(rep), encoding="utf-8")
(OUT / "detecciones.geojson").write_text(json.dumps(geo_engine.to_geojson(geo, vis["detections"])))
Image.fromarray(report_engine.heatmap(image, vis["detections"])).save(OUT / "heatmap.png")
print("informe", rep["summary"], "| recortes:", len(report_engine.crops(image, vis["detections"])))

# 4. Caso de fallo: imagen vacía sin metadatos
blank = np.zeros((300, 300, 3), np.uint8)
v0 = vision_engine.detect_people(blank, use_tiling=True, tile_size=160)
g0 = geo_engine.map_detections(v0["detections"], {"method": "none"}, (300, 300))
print("sin detecciones ->", report_engine.generate_report(v0["detections"], g0, {})["warnings"][-1])
print("OK — resultados en", OUT.resolve())
