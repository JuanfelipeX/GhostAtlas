"""Paso 3 — Modelos de detección de agua, entrenados y evaluados paso a paso.

Uso:  python src/paso3_modelos_agua.py
      (en VS Code, cada bloque "# %%" se puede correr por separado con Shift+Enter)

Etapas:
  3.1 Datos            qué recortes hay y cómo se reparten las etiquetas
  3.2 División         prueba = Bolivia completo; validación cruzada dejando un evento fuera
  3.3 Características  qué ve el modelo en cada píxel (ejemplo gráfico)
  3.4 Muestras         píxeles balanceados para entrenar
  3.5 Validación cruzada  entrenar sin un evento, predecir ese evento; repetir con cada evento
  3.6 Umbral y métricas de validación (con intervalos de confianza)
  3.7 Entrenamiento final y prueba en Bolivia (evento nunca visto)
  3.8 Guardar modelos y resumen

Funciones en src/modelos_agua.py · metodología en docs/metodologia_modelos.md
Salida: data/models/
"""
# %% 0. Configuración
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos_agua as ma

sys.stdout.reconfigure(encoding="utf-8")
ROOT = ma.ROOT
cfg = yaml.safe_load((ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
OUT = ROOT / cfg["salida"]
OUT.mkdir(parents=True, exist_ok=True)
SEMILLA = cfg["etiquetas"]["semilla"]
VENTANA = cfg["ventana_contexto"]
BINS = cfg["bins_umbral"]
BETA = cfg["beta_f"]
MODELOS = cfg["modelos_a_comparar"]
pd.set_option("display.width", 160)
T0 = time.time()


def titulo(txt):
    print(f"\n{'=' * 78}\n{txt}  ({time.time() - T0:.0f} s)\n{'=' * 78}")


def umbral_por_defecto(spec):
    """Umbral antes de aprenderlo: el fijo del modelo, 0 para índices o 0,5 para probabilidades."""
    if spec["umbral"] is not None:
        return spec["umbral"]
    return 0.0 if spec["tipo"] == "regla" else 0.5


# %% 3.1 Datos: qué recortes hay y cómo se reparten las etiquetas
titulo("3.1 DATOS — Sen1Floods11, recortes Sentinel-2 etiquetados a mano")
recortes = ma.elegir_recortes(cfg, ma.listar_recortes(cfg))
nuevos = ma.descargar_recortes(cfg, recortes["id"])
print(f"{len(recortes)} recortes de 512×512 px (10 m) · {nuevos} archivos descargados ahora")
inv = ma.inventario(cfg, recortes)
inv.to_csv(OUT / "inventario_recortes.csv", index=False)
print("Etiqueta de cada píxel: 1 agua · 0 no agua · -1 sin etiqueta (nube o fuera de lo revisado)")
print(f"Píxeles etiquetados: {inv['px_etiquetados'].sum():,} · agua: {inv['px_agua'].sum():,} "
      f"({100 * inv['px_agua'].sum() / inv['px_etiquetados'].sum():.1f} %)")
print(f"Recortes sin ningún píxel de agua: {(inv['px_agua'] == 0).sum()}")

# %% 3.2 División por evento
titulo("3.2 DIVISIÓN — por evento de inundación, nunca por píxel")
inv = ma.dividir_por_evento(inv, cfg["etiquetas"]["evento_prueba"])
tabla = inv.groupby(["conjunto", "evento"]).agg(
    recortes=("id", "size"), px_etiquetados=("px_etiquetados", "sum"), px_agua=("px_agua", "sum"),
    recortes_sin_agua=("px_agua", lambda s: int((s == 0).sum())))
tabla["pct_agua"] = (100 * tabla["px_agua"] / tabla["px_etiquetados"]).round(1)
print(tabla.to_string())
tabla.to_csv(OUT / "division_por_evento.csv")
EVENTOS_CV = sorted(inv.loc[inv["conjunto"] == "entrenamiento", "evento"].unique())
print(f"\nValidación cruzada: {len(EVENTOS_CV)} pliegues (uno por evento). "
      f"Prueba final: {cfg['etiquetas']['evento_prueba']} (no se usa para nada hasta 3.7)")

# %% 3.3 Características: qué ve el modelo en cada píxel
titulo("3.3 CARACTERÍSTICAS — lo que entra al modelo por cada píxel")
pix, ctx = ma.nombres_caracteristicas(VENTANA)
print(f"Del píxel ({len(pix)}): {', '.join(pix)}")
print(f"De su vecindario {VENTANA}×{VENTANA} ({len(ctx)}): {', '.join(ctx)}")
ej = inv[(inv["conjunto"] == "entrenamiento") & inv["pct_agua"].between(20, 50)].sort_values("pct_etiquetado").iloc[-1]
capas, y = ma.cargar_recorte(cfg, ej["id"])
v = ma.mascara_valida(capas)
F, nombres = ma.calcular_caracteristicas(capas, v, VENTANA)


def a_imagen(col):
    img = np.full(v.shape, np.nan, np.float32)
    img[v] = F[:, nombres.index(col)]
    return img


rgb = np.dstack([capas["red"], capas["green"], capas["blue"]])
rgb = np.nan_to_num(np.clip(rgb / np.nanpercentile(rgb, 98), 0, 1))
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
ax[0, 0].imshow(rgb); ax[0, 0].set_title(f"Color real · {ej['id']}")
ax[0, 1].imshow(np.ma.masked_less(y, 0), cmap="Blues", vmin=0, vmax=1)
ax[0, 1].set_title("Etiqueta a mano (azul = agua, blanco = sin etiqueta)")
for a, col, cm, lim in [(ax[0, 2], "ndwi", "RdBu", (-0.6, 0.6)), (ax[1, 0], "mndwi", "RdBu", (-0.6, 0.6)),
                        (ax[1, 1], f"ndwi_media{VENTANA}", "RdBu", (-0.6, 0.6)), (ax[1, 2], f"ndwi_desv{VENTANA}", "magma", (0, 0.3))]:
    im = a.imshow(a_imagen(col), cmap=cm, vmin=lim[0], vmax=lim[1]); a.set_title(col); fig.colorbar(im, ax=a, fraction=0.046)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("GHOST ATLAS · Características de un recorte de entrenamiento")
fig.tight_layout(); fig.savefig(OUT / "ejemplo_caracteristicas.png", dpi=90); plt.close(fig)
print(f"Ejemplo guardado: {OUT / 'ejemplo_caracteristicas.png'}")

# %% 3.4 Muestras de entrenamiento balanceadas
titulo("3.4 MUESTRAS — píxeles balanceados agua / no agua por recorte")
muestras = ma.muestrear_pixeles(cfg, inv, cfg["pixeles_por_clase_y_recorte"], VENTANA, SEMILLA)
muestras.to_parquet(OUT / "muestras_entrenamiento.parquet", index=False)
NOMBRES = [c for c in muestras.columns if c not in ("agua", "evento", "recorte")]
resumen_m = muestras.groupby("evento")["agua"].agg(pixeles="size", agua="sum")
resumen_m["pct_agua"] = (100 * resumen_m["agua"] / resumen_m["pixeles"]).round(1)
print(resumen_m.to_string())
print(f"Total: {len(muestras):,} píxeles · {muestras['agua'].mean() * 100:.1f} % agua (en la realidad ~11 %)")

# %% 3.5 Validación cruzada dejando un evento fuera
titulo("3.5 VALIDACIÓN CRUZADA — entrenar sin un evento y predecir ese evento")
H_cv = {m: {} for m in MODELOS}                       # modelo -> recorte -> histograma (2, BINS)
for ev in EVENTOS_CV:
    entreno = muestras[muestras["evento"] != ev]
    ajustados = {m: ma.entrenar(m, cfg, entreno, NOMBRES, VENTANA) for m in MODELOS}
    for cid in inv.loc[inv["pliegue"] == ev, "id"]:
        capas, y = ma.cargar_recorte(cfg, cid)
        v = ma.mascara_valida(capas, y)
        if v.sum() < 100:
            continue
        F, nombres = ma.calcular_caracteristicas(capas, v, VENTANA)
        for m in MODELOS:
            s = ma.puntajes(m, ajustados[m], F, nombres, VENTANA, SEMILLA)
            H_cv[m][cid] = ma.histograma(s, y[v], ma.CATALOGO[m]["rango"], BINS)
    # IoU del pliegue con el umbral por defecto (fijo, o 0,5 en probabilidades), solo como seguimiento
    fila = []
    for m in MODELOS:
        spec = ma.CATALOGO[m]
        k = ma.indice_umbral(umbral_por_defecto(spec), spec["rango"], BINS)
        h = sum(H_cv[m][c] for c in inv.loc[inv["pliegue"] == ev, "id"] if c in H_cv[m])
        tp, fp, fn, _ = (x[k] for x in ma.confusion_por_umbral(h))
        fila.append(f"{m}={tp / max(tp + fp + fn, 1):.2f}")
    print(f"  {ev:10s} IoU: " + "  ".join(fila))

# %% 3.6 Umbral y métricas de validación
titulo("3.6 UMBRAL Y MÉTRICAS DE VALIDACIÓN (predicciones fuera de pliegue)")
recortes_cv = sorted(set.intersection(*(set(H_cv[m]) for m in MODELOS)))
umbrales, filas_cv, filas_ev, conf_cv = {}, [], [], {}
for m in MODELOS:
    spec = ma.CATALOGO[m]
    Hm = np.stack([H_cv[m][c] for c in recortes_cv])           # (n_recortes, 2, BINS)
    if spec["umbral"] is None:
        u, k = ma.elegir_umbral(Hm.sum(0), spec["rango"], BINS, cfg["criterio_umbral"])
    else:
        u, k = spec["umbral"], ma.indice_umbral(spec["umbral"], spec["rango"], BINS)
    umbrales[m] = {"umbral": round(u, 4), "k": k, "aprendido": spec["umbral"] is None}
    conf_cv[m] = ma.confusion_recortes(Hm, k)
    filas_cv.append({"modelo": m, "tipo": spec["tipo"], "umbral": round(u, 3), **ma.metricas(*conf_cv[m].sum(0), BETA)})
    eventos = np.array([c.split("_")[0] for c in recortes_cv])
    for ev in EVENTOS_CV:
        filas_ev.append({"modelo": m, "evento": ev, **ma.metricas(*conf_cv[m][eventos == ev].sum(0), BETA)})
boot_cv = ma.bootstrap_por_recorte(conf_cv, cfg["bootstrap"], SEMILLA)
cv = pd.DataFrame(filas_cv).set_index("modelo")
cv["IoU_ic95_inf"] = boot_cv.quantile(0.025); cv["IoU_ic95_sup"] = boot_cv.quantile(0.975)
por_ev = pd.DataFrame(filas_ev)
cv["IoU_media_eventos"] = por_ev.groupby("modelo")["IoU"].mean()
cv["IoU_desv_eventos"] = por_ev.groupby("modelo")["IoU"].std()
cv = cv.sort_values("IoU", ascending=False)
cv.to_csv(OUT / "metricas_validacion_cruzada.csv"); por_ev.to_csv(OUT / "metricas_validacion_por_evento.csv", index=False)
cols = ["tipo", "umbral", "IoU", "IoU_ic95_inf", "IoU_ic95_sup", "IoU_media_eventos", "IoU_desv_eventos",
        f"F{BETA}", "precision", "recall", "MCC", "error_area_pct"]
print(cv[cols].round(3).to_string())
MEJOR = cv.index[0]
print(f"\nModelo elegido por validación cruzada: {MEJOR}  (la prueba en Bolivia NO participa en esta elección)")
print("IoU por evento (filas = evento retirado):")
print(por_ev.pivot(index="evento", columns="modelo", values="IoU")[list(cv.index)].round(2).to_string())

# %% 3.7 Entrenamiento final y prueba en Bolivia
titulo(f"3.7 PRUEBA FINAL — {cfg['etiquetas']['evento_prueba']} (evento nunca visto)")
finales = {m: ma.entrenar(m, cfg, muestras, NOMBRES, VENTANA) for m in MODELOS}
H_te = {m: [] for m in MODELOS}
for cid in inv.loc[inv["conjunto"] == "prueba", "id"]:
    capas, y = ma.cargar_recorte(cfg, cid)
    v = ma.mascara_valida(capas, y)
    if v.sum() < 100:
        continue
    F, nombres = ma.calcular_caracteristicas(capas, v, VENTANA)
    for m in MODELOS:
        H_te[m].append(ma.histograma(ma.puntajes(m, finales[m], F, nombres, VENTANA, SEMILLA), y[v], ma.CATALOGO[m]["rango"], BINS))
conf_te = {m: ma.confusion_recortes(np.stack(H_te[m]), umbrales[m]["k"]) for m in MODELOS}
boot_te = ma.bootstrap_por_recorte(conf_te, cfg["bootstrap"], SEMILLA)
te = pd.DataFrame([{"modelo": m, "umbral": umbrales[m]["umbral"], **ma.metricas(*conf_te[m].sum(0), BETA)} for m in MODELOS]).set_index("modelo")
te["IoU_ic95_inf"] = boot_te.quantile(0.025); te["IoU_ic95_sup"] = boot_te.quantile(0.975)
dif = boot_te.sub(boot_te[MEJOR], axis=0)
te[f"P(mejor_que_{MEJOR})"] = (dif > 0).mean()
te = te.loc[cv.index]
te.to_csv(OUT / "metricas_prueba.csv")
print(te[["umbral", "IoU", "IoU_ic95_inf", "IoU_ic95_sup", f"F{BETA}", "precision", "recall", "MCC",
          "exactitud_global", "error_area_pct", f"P(mejor_que_{MEJOR})"]].round(3).to_string())
c = te.loc[MEJOR]
print(f"\nMatriz de confusión de {MEJOR} en la prueba (píxeles):")
print(pd.DataFrame([[c["TP"], c["FN"]], [c["FP"], c["TN"]]], index=["real agua", "real no agua"],
                   columns=["predicho agua", "predicho no agua"]).to_string())

# gráfico: validación cruzada vs prueba, con intervalos
orden = list(cv.index)[::-1]
fig, ax = plt.subplots(figsize=(11, 6))
yy = np.arange(len(orden))
for desp, df, color, et in [(-0.2, cv, "#8aa4c8", "Validación cruzada (10 eventos)"), (0.2, te, "#1f5fa8", "Prueba Bolivia")]:
    d = df.loc[orden]
    ax.barh(yy + desp, d["IoU"], 0.4, color=color, label=et,
            xerr=[d["IoU"] - d["IoU_ic95_inf"], d["IoU_ic95_sup"] - d["IoU"]], capsize=3)
ax.set_yticks(yy, orden); ax.set_xlim(0, 1); ax.set_xlabel("IoU del agua (barra = IC 95 % por bootstrap de recortes)")
ax.legend(loc="lower right"); ax.set_title("GHOST ATLAS · Modelos de agua")
fig.tight_layout(); fig.savefig(OUT / "comparacion_modelos.png", dpi=100); plt.close(fig)

# %% 3.8 Guardar modelos y resumen
titulo("3.8 GUARDAR")
for m in MODELOS:
    joblib.dump({"nombre": m, "estimador": finales[m], "umbral": umbrales[m]["umbral"], "ventana": VENTANA,
                 "caracteristicas": NOMBRES}, OUT / f"agua_{m}.joblib")
importancias = {}
if "logistica" in finales:
    importancias["logistica_coef_estandarizados"] = dict(zip(NOMBRES, np.round(finales["logistica"][-1].coef_[0], 3).tolist()))
if "rf" in finales:
    importancias["rf_importancia_impureza"] = dict(zip(NOMBRES, np.round(finales["rf"].feature_importances_, 3).tolist()))
resumen = {
    "recortes": len(inv), "eventos_validacion": EVENTOS_CV, "evento_prueba": cfg["etiquetas"]["evento_prueba"],
    "pixeles_entrenamiento": len(muestras), "criterio_umbral": cfg["criterio_umbral"],
    "modelo_elegido_por_validacion": MEJOR, "umbrales": umbrales,
    "validacion_IoU": cv["IoU"].round(3).to_dict(), "prueba_IoU": te["IoU"].round(3).to_dict(),
    "importancias": importancias,
    "advertencia_dominio": "Sen1Floods11 S2 es L1C (techo de atmósfera); La Mojana es L2A (superficie).",
}
(OUT / "resumen_modelos.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
for k, v in importancias.items():
    print(k, v)
print(f"\nListo en {time.time() - T0:.0f} s. Archivos en {OUT}")
