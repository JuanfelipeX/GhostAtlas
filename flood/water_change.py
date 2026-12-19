"""Paso 1b — Índices de agua, máscara de nubes y mapa de cambio antes/después.

Uso:  python flood/water_change.py
Salida (data/satellite/):
  cambio_agua.tif   0 seco · 1 agua permanente · 2 agua NUEVA (inundación) · 3 agua que se retiró · 255 sin información
  antes_despues.png panel visual para revisar
  resumen_agua.json áreas en hectáreas
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import yaml
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
SECO, PERMANENTE, NUEVA, RETIRADA, SIN_INFO = 0, 1, 2, 3, 255


def leer(ruta, bandas):
    with rasterio.open(ruta) as src:
        datos = {n: src.read(i + 1).astype(np.float32) for i, n in enumerate(bandas + ["scl"])}
        perfil, fecha = src.profile, src.tags().get("fecha")
    for n in bandas:
        datos[n] = np.where(datos[n] == -9999, np.nan, datos[n] / 10000)
    return datos, perfil, fecha


def indice(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def valido(d, cfg):
    return ~np.isin(d["scl"], list(cfg["scl_invalido"])) & np.isfinite(d["green"]) & np.isfinite(d["nir"])


def rgb(d):
    img = np.dstack([d["red"], d["green"], d["blue"]])
    lo, hi = np.nanpercentile(img, (2, 98))
    return np.nan_to_num(np.clip((img - lo) / (hi - lo), 0, 1) ** 0.8)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "flood" / "config.yaml").read_text(encoding="utf-8"))
    carpeta = ROOT / cfg["salida"]
    rutas = sorted(carpeta.glob(f"{cfg['zona']['nombre'].lower().replace(' ', '_')}_*.tif"))
    (a, perfil, f_a), (b, _, f_b) = [leer(r, cfg["bandas"]) for r in rutas[:2]]
    ha_px = (cfg["resolucion_m"] ** 2) / 1e4
    u = cfg["umbral_ndwi"]

    res = {"zona": cfg["zona"]["nombre"], "fecha_antes": f_a, "fecha_despues": f_b,
           "umbral_ndwi": u, "hectareas_por_pixel": ha_px}
    capas = {}
    for etiqueta, d in (("antes", a), ("despues", b)):
        d["ndwi"] = indice(d["green"], d["nir"])           # McFeeters: agua abierta
        d["mndwi"] = indice(d["green"], d["swir16"])       # Xu: mejor con agua turbia y zonas urbanas
        d["valido"] = valido(d, cfg)
        d["agua"] = (d["ndwi"] > u) & d["valido"]
        scl_agua = (d["scl"] == cfg["scl_agua"]) & d["valido"]
        inter = (d["agua"] & scl_agua).sum(); union = (d["agua"] | scl_agua).sum()
        res[etiqueta] = {
            "pct_valido": round(100 * d["valido"].mean(), 1),
            "agua_ndwi_ha": round(d["agua"].sum() * ha_px),
            "agua_mndwi_ha": round(((d["mndwi"] > u) & d["valido"]).sum() * ha_px),
            "agua_scl_esa_ha": round(scl_agua.sum() * ha_px),
            "iou_ndwi_vs_scl": round(inter / union, 3) if union else None,
        }
        capas[etiqueta] = d

    ambos = a["valido"] & b["valido"]
    cambio = np.full(a["agua"].shape, SIN_INFO, np.uint8)
    cambio[ambos & ~a["agua"] & ~b["agua"]] = SECO
    cambio[ambos & a["agua"] & b["agua"]] = PERMANENTE
    cambio[ambos & ~a["agua"] & b["agua"]] = NUEVA
    cambio[ambos & a["agua"] & ~b["agua"]] = RETIRADA
    res["cambio_ha"] = {n: round((cambio == v).sum() * ha_px) for n, v in
                        [("seco", SECO), ("agua_permanente", PERMANENTE), ("agua_nueva_inundacion", NUEVA),
                         ("agua_retirada", RETIRADA), ("sin_informacion", SIN_INFO)]}

    p = perfil.copy(); p.update(count=1, dtype="uint8", nodata=SIN_INFO)
    with rasterio.open(carpeta / "cambio_agua.tif", "w", **p) as dst:
        dst.write(cambio, 1)
        dst.update_tags(clases="0 seco,1 agua permanente,2 agua nueva,3 agua retirada,255 sin informacion",
                        antes=f_a, despues=f_b, umbral_ndwi=u)

    # panel visual
    fig, ax = plt.subplots(2, 3, figsize=(18, 12))
    ax[0, 0].imshow(rgb(a)); ax[0, 0].set_title(f"Antes · {f_a} (color real)")
    ax[0, 1].imshow(rgb(b)); ax[0, 1].set_title(f"Después · {f_b} (color real)")
    cmap = ListedColormap(["#e9e4d4", "#1f5fa8", "#e4572e", "#9bc53d"])
    vis = np.ma.masked_equal(cambio, SIN_INFO)
    ax[0, 2].set_facecolor("#9e9e9e"); ax[0, 2].imshow(vis, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax[0, 2].set_title("Cambio: azul permanente · rojo NUEVA · verde retirada · gris sin info")
    for j, (etq, d) in enumerate((("Antes", a), ("Después", b))):
        im = ax[1, j].imshow(np.where(d["valido"], d["ndwi"], np.nan), cmap="RdBu", vmin=-0.6, vmax=0.6)
        ax[1, j].set_title(f"NDWI {etq} (azul = agua)")
    fig.colorbar(im, ax=ax[1, 1], fraction=0.046, pad=0.02, label="NDWI")
    ax[1, 2].axis("off")
    txt = (f"Agua antes:   {res['antes']['agua_ndwi_ha']:>10,} ha\n"
           f"Agua después: {res['despues']['agua_ndwi_ha']:>10,} ha\n"
           f"Agua NUEVA:   {res['cambio_ha']['agua_nueva_inundacion']:>10,} ha\n"
           f"Sin info:     {res['cambio_ha']['sin_informacion']:>10,} ha\n\n"
           f"Válido antes / después: {res['antes']['pct_valido']}% / {res['despues']['pct_valido']}%\n"
           f"IoU NDWI vs SCL (ESA): {res['antes']['iou_ndwi_vs_scl']} / {res['despues']['iou_ndwi_vs_scl']}")
    ax[1, 2].text(0, 0.5, txt, family="monospace", fontsize=13, va="center")
    for x in ax.flat[:5]:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"GHOST FLOOD · {cfg['zona']['nombre']}", fontsize=18)
    fig.tight_layout()
    fig.savefig(carpeta / "antes_despues.png", dpi=90)

    (carpeta / "resumen_agua.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
