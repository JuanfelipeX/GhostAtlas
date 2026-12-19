"""Contrato de datos común entre los tres motores.

Regla del equipo: nadie cambia estas estructuras sin avisar a los otros dos.
"""

# Niveles de revisión. Son reglas de interfaz, NO probabilidades calibradas.
HIGH_CONF = 0.70   # revisar primero
MID_CONF = 0.40    # revisión adicional
# < MID_CONF       # incierto


def review_tier(confidence: float) -> str:
    if confidence >= HIGH_CONF:
        return "alta"
    if confidence >= MID_CONF:
        return "media"
    return "baja"


def make_detection(det_id, confidence, x1, y1, x2, y2, class_name="person", source="full"):
    """Detección en píxeles (la produce el Integrante 1)."""
    tier = review_tier(confidence)
    return {
        "id": det_id,
        "class_name": class_name,
        "confidence": round(float(confidence), 3),
        "bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
        "center_pixel": {"x": int((x1 + x2) / 2), "y": int((y1 + y2) / 2)},
        "tier": tier,
        "review_required": tier != "alta",
        "source": source,  # "full" (imagen completa) o "tile" (recorte)
    }


def make_geo_feature(detection_id, longitude=None, latitude=None,
                     georeferenced=False, crs=None, method="none"):
    """Posición geográfica de una detección (la produce el Integrante 2).

    method: "geotiff" (transformación afín real), "exif_center" (solo el GPS
    del dron, aproximado) o "none" (sin georreferenciación: NO inventar).
    """
    return {
        "detection_id": detection_id,
        "longitude": longitude,
        "latitude": latitude,
        "georeferenced": georeferenced,
        "crs": crs,
        "method": method,
    }
