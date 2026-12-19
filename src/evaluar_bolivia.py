"""Evaluación del modelo empaquetado (modelo_hf/) SOLO en Bolivia: el evento que nunca vio.

Uso:  python src/evaluar_bolivia.py
Requiere: python src/exportar_modelo.py (crea modelo_hf/pesos.npz y config.json)

  B.1 Datos: los 15 recortes de Bolivia etiquetados a mano (se descargan si faltan)
  B.2 Predicción con el paquete y verificación contra el modelo original
  B.3 Métricas estándar de mapeo de agua (con intervalo de confianza por recortes)
  B.4 Métricas por recorte: ¿en cuáles falla?
  B.5 ¿Qué aprendió?: separación de probabilidades, umbral, importancia y gradiente
  B.6 Figuras y guardado
Salida: data/models/bolivia/ y modelo_hf/metricas_bolivia.json
"""
# %% 0. Configuración
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "modelo_hf"))
import modelos_agua as ma                       # noqa: E402  (solo para leer los recortes)
from ghost_atlas_agua import ModeloAgua         # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 160)
cfg = yaml.safe_load((ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
OUT = ROOT / cfg["salida"] / "bolivia"
OUT.mkdir(parents=True, exist_ok=True)
modelo = ModeloAgua.cargar(ROOT / "modelo_hf")
HA_PX = 0.01                                    # píxel de 10 m × 10 m = 100 m² = 0,01 ha
rng = np.random.default_rng(0)

# %% B.1 Datos
print("B.1 DATOS — Bolivia, Sen1Floods11 (etiquetas hechas a mano)")
ids = ma.listar_recortes(cfg).query("evento == 'Bolivia'")["id"].tolist()
ma.descargar_recortes(cfg, ids)
print(f"   {len(ids)} recortes de 512×512 px · el modelo no vio ninguno: ni para entrenar, ni para el umbral")
print(f"   modelo: red {modelo.config['arquitectura']} · {modelo.config['parametros']} parámetros · umbral {modelo.umbral}")

# %% B.2 Predicción
print("\nB.2 PREDICCIÓN")
filas, P_all, Y_all, X_muestra, Y_muestra, imagenes = [], [], [], [], [], {}
for cid in ids:
    capas, y = ma.cargar_recorte(cfg, cid)
    v = ma.mascara_valida(capas, y)
    if v.sum() < 100:
        continue
    prob, agua = modelo.predecir(capas, v)
    yy, pp = y[v] == 1, agua[v]
    tp, fp, fn, tn = (yy & pp).sum(), (~yy & pp).sum(), (yy & ~pp).sum(), (~yy & ~pp).sum()
    filas.append({"recorte": cid, "px_etiquetados": int(v.sum()), "pct_agua_real": 100 * yy.mean(),
                  "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    P_all.append(prob[v]); Y_all.append(yy)
    F = modelo.calcular_variables(capas, v)
    idx = rng.choice(len(F), size=min(len(F), 10_000), replace=False)
    X_muestra.append(F[idx]); Y_muestra.append(yy[idx])
    imagenes[cid] = (ma.color_real(capas), y, prob, agua, v)
P_all, Y_all = np.concatenate(P_all), np.concatenate(Y_all)
X_muestra, Y_muestra = np.vstack(X_muestra), np.concatenate(Y_muestra)
rec = pd.DataFrame(filas)
print(f"   {len(rec)} recortes con datos · {len(P_all):,} píxeles etiquetados · {100 * Y_all.mean():.1f} % agua")
try:
    import joblib
    original = joblib.load(ROOT / cfg["salida"] / "agua_red_neuronal.joblib")["estimador"]
    dif = np.abs(modelo.probabilidad(X_muestra[:20_000]) - original.predict_proba(X_muestra[:20_000])[:, 1]).max()
    print(f"   paquete vs. modelo original: diferencia máxima {dif:.1e}")
except FileNotFoundError:
    print("   (no está el modelo original .joblib; se evalúa solo el paquete)")

# %% B.3 Métricas de agua
print("\nB.3 MÉTRICAS ESTÁNDAR DE MAPEO DE AGUA (todos los píxeles de Bolivia)")
tp, fp, fn, tn = rec[["TP", "FP", "FN", "TN"]].sum()
m = ma.metricas(tp, fp, fn, tn)
orden = np.argsort(P_all)
rangos = np.empty(len(P_all)); rangos[orden] = np.arange(1, len(P_all) + 1)
n1, n0 = Y_all.sum(), (~Y_all).sum()
auc = (rangos[Y_all].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
conf = rec[["TP", "FP", "FN", "TN"]].to_numpy()
boot = conf[rng.integers(0, len(conf), size=(1000, len(conf)))].sum(axis=1)
iou_b = boot[:, 0] / boot[:, :3].sum(1)
f1_b = 2 * boot[:, 0] / (2 * boot[:, 0] + boot[:, 1] + boot[:, 2])
tabla = pd.DataFrame([
    ("IoU (Jaccard)", m["IoU"], f"{np.quantile(iou_b, .025):.3f}–{np.quantile(iou_b, .975):.3f}", "Superposición mancha predicha vs. real. Métrica principal"),
    ("F1 (Dice)", m["F1"], f"{np.quantile(f1_b, .025):.3f}–{np.quantile(f1_b, .975):.3f}", "= 2·IoU/(1+IoU). Usado en Sen1Floods11 y benchmarks"),
    ("Precisión (exactitud del usuario)", m["precision"], "", "De lo marcado como agua, cuánto lo es"),
    ("Recall (exactitud del productor)", m["recall"], "", "Del agua real, cuánta encontró"),
    ("Error de comisión", 1 - m["precision"], "", "Falsas alarmas / todo lo marcado como agua"),
    ("Error de omisión", 1 - m["recall"], "", "Agua perdida / toda el agua real. El más grave en emergencias"),
    ("Kappa de Cohen", m["kappa"], "", "Acuerdo descontando el azar"),
    ("MCC", m["MCC"], "", "Correlación predicho vs. real; robusta al desbalance"),
    ("AUC-ROC", auc, "", "Probabilidad de que un píxel de agua puntúe más alto que uno de tierra (sin umbral)"),
    ("Exactitud global", m["exactitud_global"], "", "Engaña: el 84 % es tierra"),
], columns=["métrica", "valor", "IC 95 %", "lectura"])
print(tabla.assign(valor=tabla["valor"].round(3)).to_string(index=False))
area_real, area_pred = (tp + fn) * HA_PX, (tp + fp) * HA_PX
print(f"\n   Área de agua real {area_real:,.0f} ha · predicha {area_pred:,.0f} ha · error {m['error_area_pct']:+.1f} %")
print(f"   Matriz de confusión (píxeles):  TP {tp:,}  FN {fn:,}  /  FP {fp:,}  TN {tn:,}")

# %% B.4 Por recorte
print("\nB.4 POR RECORTE (ordenado de peor a mejor IoU)")
def cociente(a, b):
    return np.where(b > 0, a / b.where(b > 0, 1), np.nan)      # 0/0 = indefinido, no 0 ni 100 %


rec["IoU"] = cociente(rec["TP"], rec["TP"] + rec["FP"] + rec["FN"])
rec["omision_%"] = 100 * cociente(rec["FN"], rec["TP"] + rec["FN"])
rec["comision_%"] = 100 * cociente(rec["FP"], rec["TP"] + rec["FP"])
rec["agua_real_px"] = rec["TP"] + rec["FN"]
rec["falsas_alarmas_px"] = rec["FP"]
rec = rec.sort_values("IoU", na_position="first")
print(rec[["recorte", "agua_real_px", "pct_agua_real", "IoU", "omision_%", "comision_%", "falsas_alarmas_px"]].round(2).to_string(index=False))
sin_agua = rec["TP"] + rec["FN"] == 0
print(f"   {sin_agua.sum()} recortes sin agua real: su IoU es 0 si el modelo marca cualquier píxel (omisión indefinida).")
con = rec[~sin_agua]
print(f"   Recortes con menos de 100 px de agua real: {int((rec['agua_real_px'] < 100).sum())}; ahí el IoU es inestable (pocos píxeles deciden todo).")
print(f"   IoU por recorte con agua: mediana {con['IoU'].median():.2f} · mínimo {con['IoU'].min():.2f} · máximo {con['IoU'].max():.2f}")

# %% B.5 ¿Qué aprendió?
print("\nB.5 ¿QUÉ APRENDIÓ EL MODELO? (medido en Bolivia)")
umbrales = np.linspace(0.05, 0.99, 95)
curva = []
for u in umbrales:
    pr = P_all >= u
    curva.append((pr & Y_all).sum() / (pr | Y_all).sum())
curva = np.array(curva)
u_mejor = umbrales[curva.argmax()]
print(f"   Separación: mediana de p en agua {np.median(P_all[Y_all]):.3f} · en tierra {np.median(P_all[~Y_all]):.4f} · AUC {auc:.3f}")
print(f"   Umbral usado {modelo.umbral} (elegido en Sri-Lanka) → IoU {m['IoU']:.3f}")
print(f"   Umbral ideal a posteriori {u_mejor:.2f} → IoU {curva.max():.3f}  (solo referencia: elegirlo con Bolivia sería hacer trampa)")

def iou_muestra(Xm):
    pr = modelo.probabilidad(Xm) >= modelo.umbral
    return (pr & Y_muestra).sum() / (pr | Y_muestra).sum()

base = iou_muestra(X_muestra)
nombres = modelo.caracteristicas
grupos = {"bandas crudas": modelo.bandas, "índices (NDWI, MNDWI, NDVI)": ["ndwi", "mndwi", "ndvi"],
          "contexto 5×5": [n for n in nombres if "media" in n or "desv" in n]}
imp_g, imp = {}, {}
for g, cols in grupos.items():
    Xp, perm = X_muestra.copy(), rng.permutation(len(X_muestra))
    for c in cols:
        Xp[:, nombres.index(c)] = X_muestra[perm, nombres.index(c)]
    imp_g[g] = base - iou_muestra(Xp)
for j, n in enumerate(nombres):
    Xp = X_muestra.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); imp[n] = base - iou_muestra(Xp)
G = modelo.gradiente(X_muestra)
P_m = modelo.probabilidad(X_muestra)
zona = (P_m > 0.3) & (P_m < 0.97)
grad = pd.Series(G[zona].mean(0), index=nombres)
print("   Importancia por grupo (caída del IoU al desordenarlo):")
for g, v in imp_g.items():
    print(f"      {g:30s} {v:.3f}")
print("   Dirección del gradiente ∂p/∂x cerca del umbral (+ empuja a agua):")
print("      " + grad.sort_values(ascending=False).round(3).to_string().replace("\n", "\n      "))

# %% B.6 Figuras y guardado
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
bins = np.linspace(0, 1, 51)
ax[0, 0].hist(P_all[~Y_all], bins, color="#c9b37e", alpha=0.8, label="tierra (etiqueta)")
ax[0, 0].hist(P_all[Y_all], bins, color="#1f5fa8", alpha=0.8, label="agua (etiqueta)")
ax[0, 0].axvline(modelo.umbral, color="k", ls="--", label=f"umbral {modelo.umbral}")
ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("probabilidad de agua que da el modelo"); ax[0, 0].set_ylabel("píxeles (escala log)")
ax[0, 0].set_title(f"1 · ¿Separa agua de tierra? AUC {auc:.3f}"); ax[0, 0].legend()
ax[0, 1].plot(umbrales, curva, color="#1f5fa8", lw=2)
ax[0, 1].axvline(modelo.umbral, color="k", ls="--", label=f"usado (Sri-Lanka): IoU {m['IoU']:.3f}")
ax[0, 1].axvline(u_mejor, color="#e4572e", ls=":", label=f"ideal a posteriori: IoU {curva.max():.3f}")
ax[0, 1].set_xlabel("umbral"); ax[0, 1].set_ylabel("IoU en Bolivia"); ax[0, 1].set_ylim(0, 1); ax[0, 1].legend()
ax[0, 1].set_title("2 · ¿Qué tan sensible es al umbral?")
gi = pd.Series(imp).sort_values()
ax[1, 0].barh(gi.index, gi.values, color="#2a9d8f"); ax[1, 0].axvline(0, color="k", lw=0.8)
ax[1, 0].set_title("3 · Importancia: caída del IoU al desordenar cada variable"); ax[1, 0].set_xlabel("caída de IoU")
gs = grad.sort_values()
ax[1, 1].barh(gs.index, gs.values, color=np.where(gs.values > 0, "#1f5fa8", "#c0392b")); ax[1, 1].axvline(0, color="k", lw=0.8)
ax[1, 1].set_title("4 · Gradiente ∂p/∂x: azul empuja a agua, rojo a tierra"); ax[1, 1].set_xlabel("cambio de p por +1 desv. estándar")
fig.suptitle(f"GHOST ATLAS · Red neuronal en Bolivia (no visto) · IoU {m['IoU']:.3f} · F1 {m['F1']:.3f}", fontsize=15)
fig.tight_layout(); fig.savefig(OUT / "evaluacion_bolivia.png", dpi=90); plt.close(fig)

ilustrativos = rec[rec["agua_real_px"] >= 1000]                # con agua suficiente para que el IoU diga algo
ejemplos = [ilustrativos.iloc[0]["recorte"], ilustrativos.iloc[len(ilustrativos) // 2]["recorte"], ilustrativos.iloc[-1]["recorte"]]
fig, ax = plt.subplots(3, 4, figsize=(18, 13.5))
cm_etq = ListedColormap(["#bdbdbd", "#e9e4d4", "#1f5fa8"])
for fila, (cid, nombre) in enumerate(zip(ejemplos, ["peor", "mediano", "mejor"])):
    rgb, y, prob, agua, v = imagenes[cid]
    err = np.ones(y.shape + (3,))
    err[v & (y == 1) & agua] = (0.12, 0.37, 0.66); err[v & (y == 0) & agua] = (0.89, 0.34, 0.18)
    err[v & (y == 1) & ~agua] = (0.98, 0.75, 0.10); err[~v] = (0.74, 0.74, 0.74)
    iou_r = rec.set_index("recorte").loc[cid, "IoU"]
    ax[fila, 0].imshow(rgb); ax[fila, 0].set_ylabel(f"{nombre}\n{cid}\nIoU {iou_r:.2f}", fontsize=11)
    ax[fila, 1].imshow(y + 1, cmap=cm_etq, vmin=0, vmax=2, interpolation="nearest")
    im = ax[fila, 2].imshow(prob, cmap="Blues", vmin=0, vmax=1)
    ax[fila, 3].imshow(err)
    for a in ax[fila]:
        a.set_xticks([]); a.set_yticks([])
for a, t in zip(ax[0], ["Color real", "Etiqueta: azul agua · beige tierra · gris sin etiqueta",
                        "Probabilidad de agua del modelo", "azul acierto · rojo falsa alarma · amarillo agua perdida"]):
    a.set_title(t)
fig.colorbar(im, ax=ax[:, 2], fraction=0.02)
fig.suptitle("GHOST ATLAS · Bolivia: recorte peor, mediano y mejor", fontsize=15)
fig.savefig(OUT / "ejemplos_bolivia.png", dpi=80, bbox_inches="tight"); plt.close(fig)

salida = {
    "evento": "Bolivia (Sen1Floods11, no visto)", "recortes": int(len(rec)), "pixeles": int(len(P_all)),
    "umbral": modelo.umbral,
    "metricas": {r["métrica"]: round(float(r["valor"]), 4) for _, r in tabla.iterrows()},
    "IoU_ic95": [round(float(np.quantile(iou_b, .025)), 4), round(float(np.quantile(iou_b, .975)), 4)],
    "F1_ic95": [round(float(np.quantile(f1_b, .025)), 4), round(float(np.quantile(f1_b, .975)), 4)],
    "area_ha": {"real": round(float(area_real)), "predicha": round(float(area_pred)), "error_pct": round(float(m["error_area_pct"]), 2)},
    "confusion": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
    "iou_por_recorte_con_agua": {"mediana": round(float(con["IoU"].median()), 3), "min": round(float(con["IoU"].min()), 3),
                                 "max": round(float(con["IoU"].max()), 3)},
    "recortes_sin_agua": {"n": int(sin_agua.sum()), "falsas_alarmas_px": int(rec.loc[sin_agua, "FP"].sum())},
    "umbral_ideal_a_posteriori": {"umbral": round(float(u_mejor), 2), "IoU": round(float(curva.max()), 4)},
    "importancia_grupos": {k: round(float(v), 3) for k, v in imp_g.items()},
    "gradiente_cerca_umbral": grad.round(3).to_dict(),
}
for destino in (OUT / "metricas_bolivia.json", ROOT / "modelo_hf" / "metricas_bolivia.json"):
    destino.write_text(json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8")
rec.to_csv(OUT / "metricas_por_recorte.csv", index=False)
print(f"\nGuardado en {OUT} (evaluacion_bolivia.png, ejemplos_bolivia.png, metricas_*) y modelo_hf/metricas_bolivia.json")
