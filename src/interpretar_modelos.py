"""Interpretabilidad: ¿qué mira cada modelo para decir "agua"?

Requiere los pasos 3 y 3b. Uso:  python src/interpretar_modelos.py
Todo se calcula en Bolivia, el evento que ningún modelo vio.

  I.1 Cómo sale un IoU: cuenta a mano con la matriz de confusión
  I.2 Importancia por permutación: cuánto cae el IoU si desordeno una variable (o un grupo)
  I.3 Gradiente de la red (∂p/∂x): hacia dónde empuja cada variable y con qué fuerza
  I.4 Gradiente de la pérdida por capa: tamaño de los pasos que daría el backprop
  I.5 Dependencia parcial: cómo cambia la probabilidad al mover UNA variable (y por qué rf falla)
  I.6 Coeficientes de la regresión logística en razón de momios (odds ratio)
Salida: data/models/interpretabilidad.png y interpretabilidad.json
"""
# %% 0. Configuración
import json
import sys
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
pd.set_option("display.width", 160)
cfg = yaml.safe_load((ma.ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
OUT = ma.ROOT / cfg["salida"]
VENTANA = cfg["ventana_contexto"]
MODELOS = ["red_neuronal", "hgb", "rf", "logistica"]
GRUPOS = {"bandas crudas": ma.BANDAS, "índices": ["ndwi", "mndwi", "ndvi"],
          "contexto 5×5": [f"{i}_{s}{VENTANA}" for i in ("ndwi", "mndwi") for s in ("media", "desv")]}
paq = {m: joblib.load(OUT / f"agua_{m}.joblib") for m in MODELOS}
inv = pd.read_csv(OUT / "inventario_recortes.csv")
muestras = pd.read_parquet(OUT / "muestras_entrenamiento.parquet")
rng = np.random.default_rng(0)
resultado = {}

# píxeles de Bolivia con su proporción real (~16 % agua), hasta 10 000 por recorte
Fs, ys = [], []
for cid in inv.loc[inv["evento"] == cfg["etiquetas"]["evento_prueba"], "id"]:
    capas, y = ma.cargar_recorte(cfg, cid)
    v = ma.mascara_valida(capas, y)
    if v.sum() < 100:
        continue
    F, NOMBRES = ma.calcular_caracteristicas(capas, v, VENTANA)
    idx = rng.choice(len(F), size=min(len(F), 10_000), replace=False)
    Fs.append(F[idx]); ys.append(y[v][idx])
X, Y = np.vstack(Fs), np.concatenate(ys).astype(bool)
print(f"Datos de interpretación: {len(X):,} píxeles de Bolivia · {100 * Y.mean():.1f} % agua\n")


def prob(m, Xm):
    return paq[m]["estimador"].predict_proba(Xm)[:, 1]


def iou(m, Xm):
    pr = prob(m, Xm) >= paq[m]["umbral"]
    return (pr & Y).sum() / (pr | Y).sum()


# %% I.1 Cómo sale un IoU
print("I.1 CÓMO SALE UN IoU (prueba Bolivia, todos los píxeles)")
te = pd.read_csv(OUT / "metricas_prueba.csv").set_index("modelo")
for m in ("ndwi_0", "rf"):
    tp, fp, fn = te.loc[m, ["TP", "FP", "FN"]]
    print(f"   {m:7s}: IoU = TP / (TP + FP + FN) = {tp:,.0f} / ({tp:,.0f} + {fp:,.0f} + {fn:,.0f}) = {tp / (tp + fp + fn):.3f}")
print("   TP agua bien encontrada · FP falsa alarma · FN agua perdida. Los TN (tierra bien) NO entran.\n")

# %% I.2 Importancia por permutación
print("I.2 IMPORTANCIA POR PERMUTACIÓN — caída del IoU al desordenar una variable (3 repeticiones)")
imp, imp_g = {}, {}
for m in MODELOS:
    base = iou(m, X)
    caidas = {}
    for j, n in enumerate(NOMBRES):
        r = []
        for _ in range(3):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); r.append(base - iou(m, Xp))
        caidas[n] = np.mean(r)
    imp[m] = caidas
    g = {}
    for gn, cols in GRUPOS.items():
        Xp = X.copy(); perm = rng.permutation(len(X))
        for c in cols:                                  # mismo orden en el grupo: conserva su relación interna
            Xp[:, NOMBRES.index(c)] = X[perm, NOMBRES.index(c)]
        g[gn] = base - iou(m, Xp)
    imp_g[m] = g
    print(f"   {m:13s} IoU base {base:.3f}")
tabla = pd.DataFrame(imp).round(3)
print(tabla.to_string())
print("\n   Por grupo (desordenar todo el grupo junto, evita que variables parecidas se 'cubran' entre sí):")
print(pd.DataFrame(imp_g).round(3).to_string())
resultado["permutacion"] = tabla.to_dict(); resultado["permutacion_grupos"] = pd.DataFrame(imp_g).round(3).to_dict()

# %% I.3 Gradiente de la red respecto a la entrada
print("\nI.3 GRADIENTE DE LA RED ∂p/∂x (por 1 desviación estándar de cada variable)")
red = paq["red_neuronal"]["estimador"]
G, P = red.gradiente_entrada(X)
zona = (P > 0.3) & (P < 0.97)                    # cerca del umbral (0,895): donde se decide
grad = pd.DataFrame({
    "media_cerca_umbral": G[zona].mean(0), "pct_positivo": 100 * (G[zona] > 0).mean(0),
    "media_agua_segura": G[P >= 0.97].mean(0), "media_tierra_segura": G[P <= 0.3].mean(0)}, index=NOMBRES)
print(f"   {zona.sum():,} píxeles cerca del umbral (0,3 < p < 0,97)")
print(grad.round(4).to_string())
print("   Signo +: subir la variable empuja hacia 'agua'. Lejos del umbral el gradiente ≈ 0: la sigmoide se satura.")
resultado["gradiente_red"] = grad.round(4).to_dict()

# %% I.4 Gradiente de la pérdida por capa
print("\nI.4 GRADIENTE DE LA PÉRDIDA POR CAPA (en Bolivia, con los pesos finales)")
Xs = (X - red.media) / red.desv
p, cache = red._adelante(Xs[:20_000])
gW, gb = red._atras(p, Y[:20_000].astype(np.float32), cache)
lr = cfg["hiperparametros"]["red_neuronal"]["lr"]
for i, (g, W) in enumerate(zip(gW, red.W), 1):
    print(f"   capa {i}: |∂L/∂W| medio {np.abs(g).mean():.2e} · |W| medio {np.abs(W).mean():.3f} · "
          f"paso SGD η·|∂L/∂W| = {lr * np.abs(g).mean():.1e} (con Adam el paso es ≈ η por parámetro)")

# %% I.5 Dependencia parcial
print("\nI.5 DEPENDENCIA PARCIAL — mover UNA variable y dejar las demás como están")
sub = X[rng.choice(len(X), 3000, replace=False)]
rejillas = {"ndwi": np.linspace(-0.6, 0.9, 31), "green": np.linspace(0.0, 0.25, 31)}
pdp = {v: {} for v in rejillas}
for var, rej in rejillas.items():
    j = NOMBRES.index(var)
    for m in MODELOS:
        curva = []
        for val in rej:
            Xg = sub.copy(); Xg[:, j] = val; curva.append(prob(m, Xg).mean())
        pdp[var][m] = curva
rango_entreno = muestras.loc[muestras["agua"] == 1, ["ndwi", "green"]].quantile([0.05, 0.95])
rango_bolivia = pd.DataFrame(X[Y][:, [NOMBRES.index("ndwi"), NOMBRES.index("green")]], columns=["ndwi", "green"]).quantile([0.05, 0.95])
print("   rango 5–95 % del AGUA:  entrenamiento", rango_entreno.round(3).to_dict("list"),
      "· Bolivia", rango_bolivia.round(3).to_dict("list"))
print("   Ojo: NDWI se calcula con verde y NIR; moverlo solo crea combinaciones que no existen. Es una lectura")
print("   aproximada del comportamiento del modelo, no de la física.")

# %% I.6 Logística en razón de momios
print("\nI.6 REGRESIÓN LOGÍSTICA — razón de momios por +1 desviación estándar")
coef = paq["logistica"]["estimador"][-1].coef_[0]
om = pd.Series(np.exp(coef), index=NOMBRES).sort_values()
print("   " + om.round(2).to_string().replace("\n", "\n   "))
print("   >1 multiplica los momios de 'agua'; <1 los divide. Variables correlacionadas se reparten el efecto")
print("   (p. ej. verde y NDWI con signos opuestos): por eso la permutación por grupos es más confiable.")
resultado["logistica_odds_ratio"] = om.round(3).to_dict()

# %% Figura
fig, ax = plt.subplots(2, 2, figsize=(16, 12))
colores = {"red_neuronal": "#1f5fa8", "hgb": "#2a9d8f", "rf": "#e4572e", "logistica": "#8d6cab"}
orden = tabla.mean(axis=1).sort_values().index
yy = np.arange(len(orden))
for k, m in enumerate(MODELOS):
    ax[0, 0].barh(yy + (k - 1.5) * 0.2, tabla.loc[orden, m], 0.2, color=colores[m], label=m)
ax[0, 0].set_yticks(yy, orden); ax[0, 0].axvline(0, color="k", lw=0.8)
ax[0, 0].set_title("1 · Importancia: caída del IoU al desordenar la variable\n(más larga = el modelo depende más de ella)")
ax[0, 0].legend(); ax[0, 0].set_xlabel("caída de IoU en Bolivia")

g = grad["media_cerca_umbral"].sort_values()
ax[0, 1].barh(g.index, g.values, color=np.where(g.values > 0, "#1f5fa8", "#c0392b"))
ax[0, 1].axvline(0, color="k", lw=0.8)
ax[0, 1].set_title("2 · Red neuronal: dirección del gradiente ∂p/∂x cerca del umbral\nazul = empuja a 'agua' · rojo = empuja a 'no agua'")
ax[0, 1].set_xlabel("cambio de probabilidad por +1 desviación estándar")

for a, var, txt in [(ax[1, 0], "ndwi", "NDWI"), (ax[1, 1], "green", "reflectancia verde")]:
    rej = rejillas[var]
    a.axvspan(*rango_entreno[var], color="#cccccc", alpha=0.5, label="agua de entrenamiento (5–95 %)")
    a.axvspan(*rango_bolivia[var], color="#f4d35e", alpha=0.35, label="agua de Bolivia (5–95 %)")
    for m in MODELOS:
        a.plot(rej, pdp[var][m], color=colores[m], lw=2, label=m)
    a.set_ylim(0, 1); a.set_xlabel(txt); a.set_ylabel("probabilidad media de agua")
    a.set_title(f"{3 if var == 'ndwi' else 4} · Dependencia parcial: mover solo {txt}")
    a.legend(fontsize=8, loc="best")
fig.suptitle("GHOST ATLAS · ¿Qué mira cada modelo? (todo medido en Bolivia, evento no visto)", fontsize=15)
fig.tight_layout(); fig.savefig(OUT / "interpretabilidad.png", dpi=90); plt.close(fig)

ej = inv[(inv["evento"] != "Bolivia") & inv["pct_agua"].between(20, 50)].sort_values("pct_etiquetado").iloc[-1]
ma.figura_caracteristicas(cfg, ej["id"], VENTANA, OUT / "ejemplo_caracteristicas.png")
(OUT / "interpretabilidad.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
print(f"\nGuardado: {OUT / 'interpretabilidad.png'} · ejemplo_caracteristicas.png (colores corregidos) · interpretabilidad.json")
