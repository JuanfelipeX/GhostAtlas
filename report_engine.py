"""INTEGRANTE 3 — Inteligencia de rescate: incertidumbre, mapa de calor e informe.

Reto: que nadie confunda una detección de IA con una persona confirmada.
"""
from datetime import datetime

import cv2
import numpy as np

DISCLAIMER = (
    "Prototipo experimental. Cada detección debe ser verificada por personal humano. "
    "La puntuación del modelo NO es una probabilidad calibrada. "
    "Una zona sin detecciones NO equivale a una zona sin personas."
)


def heatmap(image_rgb, detections, alpha=0.45):
    """Mapa de calor de dónde están las detecciones (ponderado por confianza).

    Muestra dónde mirar primero; no prueba presencia ni ausencia de personas.
    """
    h, w = image_rgb.shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)
    for d in detections:
        b = d["bbox"]
        r = max(8, int(max(b["x2"] - b["x1"], b["y2"] - b["y1"]) * 1.5))
        cv2.circle(acc, (d["center_pixel"]["x"], d["center_pixel"]["y"]), r, d["confidence"], -1)
    if acc.max() == 0:
        return image_rgb.copy()
    k = int(max(h, w) / 25) | 1
    acc = cv2.GaussianBlur(acc, (k, k), 0)
    acc = (acc / acc.max() * 255).astype(np.uint8)
    color = cv2.cvtColor(cv2.applyColorMap(acc, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mask = (acc > 10)[..., None]
    blended = cv2.addWeighted(image_rgb, 1 - alpha, color, alpha, 0)
    return np.where(mask, blended, image_rgb)


def crops(image_rgb, detections, pad=0.6, min_side=96):
    """Evidencia visual: un recorte ampliado por detección."""
    h, w = image_rgb.shape[:2]
    out = []
    for d in detections:
        b = d["bbox"]
        bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
        x1, y1 = max(0, int(b["x1"] - bw * pad)), max(0, int(b["y1"] - bh * pad))
        x2, y2 = min(w, int(b["x2"] + bw * pad)), min(h, int(b["y2"] + bh * pad))
        c = image_rgb[y1:y2, x1:x2]
        if c.size and min(c.shape[:2]) < min_side:
            s = min_side / min(c.shape[:2])
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        out.append((d, c))
    return out


def generate_report(detections, geo_result, image_metadata):
    """Contrato del Integrante 3."""
    geo_by_id = {f["detection_id"]: f for f in geo_result.get("features", [])}
    tiers = {t: sum(d["tier"] == t for d in detections) for t in ("alta", "media", "baja")}
    rows = []
    for d in sorted(detections, key=lambda x: -x["confidence"]):
        g = geo_by_id.get(d["id"], {})
        rows.append({
            "id": d["id"],
            "confianza": d["confidence"],
            "prioridad": {"alta": "1 · revisar primero", "media": "2 · revisión adicional",
                          "baja": "3 · incierto"}[d["tier"]],
            "pixel_x": d["center_pixel"]["x"],
            "pixel_y": d["center_pixel"]["y"],
            "latitud": g.get("latitude"),
            "longitud": g.get("longitude"),
            "ubicacion": g.get("method", "none"),
            "relativa": g.get("relative_position"),
            "origen": d.get("source"),
        })

    warnings = [DISCLAIMER, geo_result.get("warning", "")]
    if not detections:
        warnings.append("No hubo detecciones. Esto puede deberse a oclusión, escala, "
                        "iluminación o a que el modelo no fue entrenado con imágenes aéreas.")
    if tiers["baja"] + tiers["media"] > tiers["alta"]:
        warnings.append("La mayoría de detecciones son dudosas: priorizar revisión humana completa.")

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "image": image_metadata,
        "summary": {"total": len(detections), **tiers},
        "detections": rows,
        "warnings": [w for w in warnings if w],
    }


def report_markdown(report):
    s = report["summary"]
    lines = [
        "# GHOST ATLAS — Informe de revisión",
        f"Generado: {report['generated_at']}  ",
        f"Imagen: {report['image'].get('filename', '-')}  ",
        f"Modelo: {report['image'].get('weights', '-')} · umbral {report['image'].get('conf', '-')}",
        "",
        f"**Posibles personas: {s['total']}** — alta: {s['alta']} · media: {s['media']} · baja: {s['baja']}",
        "",
        "## Advertencias",
        *[f"- {w}" for w in report["warnings"]],
        "",
        "## Detecciones (orden de revisión)",
        "| ID | Confianza | Prioridad | Píxel (x,y) | Lat, Lon | Ubicación |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["detections"]:
        latlon = (f"{r['latitud']:.6f}, {r['longitud']:.6f}" if r["latitud"] is not None
                  else (r["relativa"] or "—"))
        lines.append(f"| {r['id']} | {r['confianza']:.2f} | {r['prioridad']} | "
                     f"{r['pixel_x']},{r['pixel_y']} | {latlon} | {r['ubicacion']} |")
    lines += ["", "> Requiere validación humana antes de cualquier decisión operativa."]
    return "\n".join(lines)
