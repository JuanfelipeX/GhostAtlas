"""INTEGRANTE 1 — Motor de visión.

Reto: detectar personas pequeñas y parcialmente ocultas en imágenes aéreas.
Estrategia: imagen completa + recortes solapados (tiling) + fusión con NMS.

Prueba independiente:  python vision_engine.py ruta/a/imagen.jpg
"""
import time
from functools import lru_cache

import cv2
import numpy as np

from contracts import make_detection

PERSON_CLASS = 0  # "person" en COCO
COLORS_RGB = {"alta": (0, 200, 0), "media": (255, 215, 0), "baja": (255, 110, 0)}


@lru_cache(maxsize=2)
def load_model(weights: str = "yolov8n.pt"):
    from ultralytics import YOLO
    return YOLO(weights)


def _person_class_ids(model):
    """COCO usa 0 = person. Pesos VisDrone usan 'pedestrian' y 'people'."""
    names = {i: n.lower() for i, n in model.names.items()}
    ids = [i for i, n in names.items() if n in ("person", "pedestrian", "people")]
    return ids or [PERSON_CLASS]


def _predict(model, img_bgr, conf, imgsz, classes):
    res = model.predict(img_bgr, conf=conf, imgsz=imgsz, classes=classes, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    xyxy = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()[:, None]
    return np.hstack([xyxy, scores]).astype(np.float32)


def _tiles(h, w, tile, overlap):
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            yield max(x, 0), max(y, 0)


def _nms(boxes, iou=0.5):
    if len(boxes) == 0:
        return boxes
    rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    keep = cv2.dnn.NMSBoxes(rects, boxes[:, 4].tolist(), 0.0, iou)
    keep = np.array(keep, dtype=int).flatten()
    return boxes[keep]


def annotate(image_rgb, detections):
    out = image_rgb.copy()
    thick = max(2, int(round(max(out.shape[:2]) / 600)))
    for d in detections:
        b, color = d["bbox"], COLORS_RGB[d["tier"]]
        cv2.rectangle(out, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, thick)
        label = f'#{d["id"]} {d["confidence"]:.2f}'
        cv2.putText(out, label, (b["x1"], max(12, b["y1"] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, color, max(1, thick - 1), cv2.LINE_AA)
    return out


def detect_people(image_rgb, conf=0.25, imgsz=640, use_tiling=False,
                  tile_size=640, overlap=0.2, weights="yolov8n.pt"):
    """Contrato del Integrante 1.

    image_rgb: np.ndarray HxWx3 en RGB (como sale de PIL).
    Devuelve {"detections", "annotated_image", "count", "meta"}.
    """
    t0 = time.time()
    model = load_model(weights)
    classes = _person_class_ids(model)
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    # columnas: x1, y1, x2, y2, score, origen (0 = imagen completa, 1 = recorte)
    def with_source(b, flag):
        return np.hstack([b, np.full((len(b), 1), flag, dtype=np.float32)])

    all_boxes = [with_source(_predict(model, img_bgr, conf, imgsz, classes), 0)]

    n_tiles = 0
    if use_tiling and max(h, w) > tile_size:
        for x, y in _tiles(h, w, tile_size, overlap):
            crop = img_bgr[y:y + tile_size, x:x + tile_size]
            b = _predict(model, crop, conf, imgsz, classes)
            n_tiles += 1
            if len(b):
                b[:, [0, 2]] += x
                b[:, [1, 3]] += y
                all_boxes.append(with_source(b, 1))

    boxes = _nms(np.vstack(all_boxes))
    boxes = boxes[np.argsort(-boxes[:, 4])] if len(boxes) else boxes

    detections = [
        make_detection(i + 1, b[4], *np.clip(b[:4], 0, [w, h, w, h]),
                       source="tile" if b[5] else "full")
        for i, b in enumerate(boxes)
    ]
    return {
        "detections": detections,
        "annotated_image": annotate(image_rgb, detections),
        "count": len(detections),
        "meta": {
            "weights": weights, "conf": conf, "imgsz": imgsz,
            "tiling": use_tiling, "tiles": n_tiles,
            "image_size": [w, h], "seconds": round(time.time() - t0, 2),
        },
    }


def compare_strategies(image_rgb, conf=0.25, weights="yolov8n.pt"):
    """Experimento del reto 1: ¿cuánto cambia el resultado según la estrategia?"""
    runs = {
        "completa_640": dict(imgsz=640),
        "completa_1280": dict(imgsz=1280),
        "tiling_640": dict(imgsz=640, use_tiling=True),
    }
    rows = []
    for name, kw in runs.items():
        r = detect_people(image_rgb, conf=conf, weights=weights, **kw)
        rows.append({"estrategia": name, "detecciones": r["count"],
                     "alta": sum(d["tier"] == "alta" for d in r["detections"]),
                     "segundos": r["meta"]["seconds"]})
    return rows


if __name__ == "__main__":
    import sys
    from PIL import Image
    img = np.array(Image.open(sys.argv[1]).convert("RGB"))
    for row in compare_strategies(img):
        print(row)
