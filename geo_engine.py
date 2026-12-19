"""INTEGRANTE 2 — Motor geoespacial.

Reto: convertir detecciones en píxeles en información geográfica útil,
SIN inventar coordenadas.

Tres casos, de mejor a peor:
  1. GeoTIFF (p. ej. ortoimagen IGAC): transformación afín real -> lat/lon por detección.
  2. JPG de dron con GPS en EXIF (DJI, etc.): solo la posición del dron (aproximada).
  3. Imagen sin metadatos: posición relativa en la imagen, sin coordenadas.

Prueba independiente:  python geo_engine.py ruta/a/ortoimagen.tif
"""
import io

import numpy as np
from PIL import Image

from contracts import make_geo_feature


# ---------------------------------------------------------------- lectura
def load_image(data: bytes, filename: str):
    """Devuelve (image_rgb, georef). georef describe cómo ubicar la imagen."""
    name = filename.lower()
    if name.endswith((".tif", ".tiff")):
        return _load_geotiff(data)
    img = Image.open(io.BytesIO(data))
    georef = _exif_gps(img)
    return np.array(img.convert("RGB")), georef


def _load_geotiff(data: bytes):
    import rasterio
    from rasterio.io import MemoryFile

    with MemoryFile(data) as mem, mem.open() as src:
        bands = src.read(indexes=list(range(1, min(src.count, 3) + 1)))
        if bands.shape[0] == 1:
            bands = np.repeat(bands, 3, axis=0)
        img = np.moveaxis(bands, 0, -1)
        if img.dtype != np.uint8:  # estirar a 0–255 para YOLO
            lo, hi = np.percentile(img, (2, 98))
            img = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        georef = {
            "method": "geotiff" if src.crs else "none",
            "crs": src.crs.to_string() if src.crs else None,
            "transform": src.transform,
            "bounds": tuple(src.bounds),
            "pixel_size": (abs(src.transform.a), abs(src.transform.e)),
        }
    return img, georef


def _exif_gps(img):
    try:
        gps = img.getexif().get_ifd(0x8825)
    except Exception:
        gps = {}
    if not gps or 2 not in gps or 4 not in gps:
        return {"method": "none", "crs": None}

    def dms(v, ref):
        d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return -d if ref in ("S", "W") else d

    return {
        "method": "exif_center",
        "crs": "EPSG:4326",
        "lat": dms(gps[2], gps.get(1, "N")),
        "lon": dms(gps[4], gps.get(3, "E")),
        "altitude_m": float(gps[6]) if 6 in gps else None,
    }


# ---------------------------------------------------------------- mapeo
def map_detections(detections, georef, image_size):
    """Contrato del Integrante 2.

    Devuelve {"features", "crs", "method", "warning"}.
    """
    method = georef.get("method", "none")
    w, h = image_size
    features = []

    if method == "geotiff":
        from rasterio.transform import xy
        from rasterio.warp import transform as reproject

        cols = [d["center_pixel"]["x"] for d in detections]
        rows = [d["center_pixel"]["y"] for d in detections]
        if detections:
            xs, ys = xy(georef["transform"], rows, cols)
            lons, lats = reproject(georef["crs"], "EPSG:4326", list(np.atleast_1d(xs)),
                                   list(np.atleast_1d(ys)))
        else:
            lons, lats = [], []
        for d, lon, lat in zip(detections, lons, lats):
            features.append(make_geo_feature(d["id"], lon, lat, True, "EPSG:4326", "geotiff"))
        warning = ("Coordenadas derivadas de la georreferenciación del GeoTIFF. "
                   "Su precisión depende de la ortoimagen original.")

    elif method == "exif_center":
        # TODO (reto avanzado): proyectar cada píxel al suelo usando altitud,
        # distancia focal, tamaño del sensor y orientación del gimbal (solo vista cenital).
        for d in detections:
            features.append(make_geo_feature(d["id"], georef["lon"], georef["lat"],
                                             False, "EPSG:4326", "exif_center"))
        warning = ("Solo se conoce la posición GPS del dron. Todas las detecciones se "
                   "ubican en ese punto de forma aproximada; no es la posición de cada persona.")

    else:
        for d in detections:
            f = make_geo_feature(d["id"])
            f["relative_position"] = _relative(d["center_pixel"], w, h)
            features.append(f)
        warning = "La imagen no está georreferenciada: solo hay posiciones relativas en la imagen."

    return {"features": features, "crs": georef.get("crs"), "method": method, "warning": warning}


def _relative(center, w, h):
    col = "izquierda" if center["x"] < w / 3 else "derecha" if center["x"] > 2 * w / 3 else "centro"
    row = "superior" if center["y"] < h / 3 else "inferior" if center["y"] > 2 * h / 3 else "media"
    return f"zona {row}-{col}"


def to_geojson(geo_result, detections):
    by_id = {d["id"]: d for d in detections}
    feats = []
    for f in geo_result["features"]:
        if f["longitude"] is None:
            continue
        d = by_id[f["detection_id"]]
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [f["longitude"], f["latitude"]]},
            "properties": {"id": d["id"], "confidence": d["confidence"],
                           "tier": d["tier"], "method": f["method"]},
        })
    return {"type": "FeatureCollection", "features": feats}


# ---------------------------------------------------------------- capas de contexto
def load_context_layer(path, bounds_wgs84=None):
    """Carga una capa vectorial (vías, hidrografía...) descargada de IGAC/ICDE.

    Acepta .shp, .gpkg, .geojson. Recorta a la zona de la imagen si se da bounds.
    """
    import geopandas as gpd

    gdf = gpd.read_file(path)
    if gdf.crs is not None:
        gdf = gdf.to_crs("EPSG:4326")
    if bounds_wgs84:
        minx, miny, maxx, maxy = bounds_wgs84
        gdf = gdf.cx[minx:maxx, miny:maxy]
    return gdf


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    with open(path, "rb") as fh:
        img, georef = load_image(fh.read(), path)
    print("tamaño:", img.shape, "| método:", georef["method"], "| CRS:", georef.get("crs"))
    fake = [{"id": 1, "center_pixel": {"x": img.shape[1] // 2, "y": img.shape[0] // 2}}]
    print(map_detections(fake, georef, (img.shape[1], img.shape[0])))
