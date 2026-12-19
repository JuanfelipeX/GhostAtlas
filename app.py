"""GHOST ATLAS — dashboard (Integrante 3). Ejecutar: streamlit run app.py"""
import json
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

import geo_engine
import report_engine
import vision_engine

st.set_page_config(page_title="GHOST ATLAS", page_icon="🛰️", layout="wide")
st.title("🛰️ GHOST ATLAS")
st.caption("Búsqueda y rescate asistida por Computer Vision · prototipo experimental")
st.warning(report_engine.DISCLAIMER)

with st.sidebar:
    st.header("Parámetros")
    weights = st.text_input("Pesos del modelo", "yolov8n.pt",
                            help="yolov8n.pt (COCO) o unos pesos entrenados con VisDrone")
    conf = st.slider("Umbral mínimo de confianza", 0.05, 0.90, 0.25, 0.05)
    imgsz = st.select_slider("Resolución de inferencia", [640, 960, 1280], 640)
    use_tiling = st.toggle("Tiling (personas pequeñas)", value=True)
    tile = st.select_slider("Tamaño de recorte", [320, 480, 640, 800], 640, disabled=not use_tiling)
    st.markdown("🟩 ≥ 0.70 revisar primero  \n🟨 0.40–0.69 revisión adicional  \n🟧 < 0.40 incierto")

uploaded = st.file_uploader("Carga una imagen aérea (JPG, PNG o GeoTIFF)",
                            type=["jpg", "jpeg", "png", "tif", "tiff"])

if uploaded and st.button("Analizar", type="primary"):
    with st.spinner("Analizando…"):
        image, georef = geo_engine.load_image(uploaded.getvalue(), uploaded.name)
        vis = vision_engine.detect_people(image, conf=conf, imgsz=imgsz, use_tiling=use_tiling,
                                          tile_size=tile, weights=weights)
        geo = geo_engine.map_detections(vis["detections"], georef, vis["meta"]["image_size"])
        report = report_engine.generate_report(
            vis["detections"], geo, {"filename": uploaded.name, **vis["meta"]})
    st.session_state.result = dict(image=image, vis=vis, geo=geo, report=report)

res = st.session_state.get("result")
if not res:
    st.stop()

vis, geo, report, image = res["vis"], res["geo"], res["report"], res["image"]
s = report["summary"]
c = st.columns(5)
c[0].metric("Posibles personas", s["total"])
c[1].metric("🟩 Alta", s["alta"])
c[2].metric("🟨 Media", s["media"])
c[3].metric("🟧 Baja", s["baja"])
c[4].metric("Tiempo (s)", vis["meta"]["seconds"])

if s["total"] == 0:
    st.error("Sin detecciones. **Ausencia de detecciones ≠ ausencia de personas.** "
             "Revise la imagen manualmente.")

t1, t2, t3, t4, t5 = st.tabs(["Detecciones", "Mapa de calor", "Evidencia", "Mapa", "Informe"])

with t1:
    a, b = st.columns(2)
    a.image(image, caption="Original")
    b.image(vis["annotated_image"], caption="Detecciones")
    if report["detections"]:
        st.dataframe(pd.DataFrame(report["detections"]), hide_index=True)

with t2:
    st.image(report_engine.heatmap(image, vis["detections"]),
             caption="Dónde mirar primero. No indica ausencia de personas en zonas frías.")

with t3:
    ev = report_engine.crops(image, vis["detections"])
    if not ev:
        st.info("No hay recortes para revisar.")
    cols = st.columns(4)
    for i, (d, crop) in enumerate(ev):
        with cols[i % 4]:
            st.image(crop, caption=f'#{d["id"]} · {d["confidence"]:.2f} · {d["tier"]}')
            st.radio("Verificación", ["Pendiente", "Persona", "Falso positivo"],
                     key=f'verify_{d["id"]}', horizontal=True, label_visibility="collapsed")

with t4:
    st.info(geo["warning"])
    pts = [f for f in geo["features"] if f["latitude"] is not None]
    if pts:
        st.map(pd.DataFrame({"lat": [p["latitude"] for p in pts],
                             "lon": [p["longitude"] for p in pts]}))

with t5:
    verified = {k.split("_")[1]: v for k, v in st.session_state.items() if k.startswith("verify_")}
    for r in report["detections"]:
        r["verificacion_humana"] = verified.get(str(r["id"]), "Pendiente")
    md = report_engine.report_markdown(report)
    st.markdown(md)

    buf = BytesIO()
    Image.fromarray(vis["annotated_image"]).save(buf, format="PNG")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Imagen anotada (PNG)", buf.getvalue(), "ghost_atlas.png", "image/png")
    d2.download_button("Informe (Markdown)", md, "ghost_atlas_informe.md", "text/markdown")
    d3.download_button("Informe (JSON)", json.dumps(report, ensure_ascii=False, indent=2, default=str),
                       "ghost_atlas_informe.json", "application/json")
    d4.download_button("Detecciones (GeoJSON)",
                       json.dumps(geo_engine.to_geojson(geo, vis["detections"])),
                       "ghost_atlas.geojson", "application/geo+json")
