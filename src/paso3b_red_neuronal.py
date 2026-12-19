"""Paso 3b — Red neuronal con backpropagation explícito (NumPy, sin librerías de deep learning).

Requiere haber corrido el paso 3 (usa data/models/muestras_entrenamiento.parquet y el inventario).
Uso:  python src/paso3b_red_neuronal.py

  3b.1 Datos: entrenamiento = 9 eventos · validación = Sri-Lanka · prueba = Bolivia
  3b.2 Arquitectura y número de parámetros
  3b.3 Verificación del gradiente: backprop vs diferencias finitas
  3b.4 Entrenamiento época por época (curva de pérdida entreno vs validación)
  3b.5 Umbral con el evento de validación y prueba en Bolivia
  3b.6 Guardar (queda disponible para el paso 4 y para probar_modelo.py)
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
cfg = yaml.safe_load((ma.ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
OUT = ma.ROOT / cfg["salida"]
VENTANA, BINS, BETA = cfg["ventana_contexto"], cfg["bins_umbral"], cfg["beta_f"]
EV_VAL = cfg["evento_validacion_red"]
muestras = pd.read_parquet(OUT / "muestras_entrenamiento.parquet")
inv = ma.dividir_por_evento(pd.read_csv(OUT / "inventario_recortes.csv"), cfg["etiquetas"]["evento_prueba"])
NOMBRES = [c for c in muestras.columns if c not in ("agua", "evento", "recorte")]


def histogramas(modelo, ids):
    hs = []
    for cid in ids:
        capas, y = ma.cargar_recorte(cfg, cid)
        v = ma.mascara_valida(capas, y)
        if v.sum() < 100:
            continue
        F, nombres = ma.calcular_caracteristicas(capas, v, VENTANA)
        hs.append(ma.histograma(ma.puntajes("red_neuronal", modelo, F, nombres, VENTANA), y[v], (0, 1), BINS))
    return np.stack(hs)


# %% 3b.1 Datos
print("3b.1 DATOS")
tr, va = muestras[muestras["evento"] != EV_VAL], muestras[muestras["evento"] == EV_VAL]
Xtr, ytr = tr[NOMBRES].to_numpy(), tr["agua"].to_numpy()
Xva, yva = va[NOMBRES].to_numpy(), va["agua"].to_numpy()
print(f"   entrenamiento {len(Xtr):,} px de {tr['evento'].nunique()} eventos · validación {len(Xva):,} px ({EV_VAL}) · "
      f"prueba Bolivia (recortes completos)")

# %% 3b.2 Arquitectura
red = ma.crear_estimador("red_neuronal", cfg)
red._iniciar(len(NOMBRES))
tam = [len(NOMBRES), *red.ocultas, 1]
print("\n3b.2 ARQUITECTURA")
for i, (a, b) in enumerate(zip(tam[:-1], tam[1:]), 1):
    act = "ReLU" if i < len(tam) - 1 else "sigmoide"
    print(f"   capa {i}: {a:3d} → {b:3d}  ({a * b + b:4d} parámetros, activación {act})")
print(f"   total: {red.n_parametros()} parámetros · {len(red.ocultas)} capas ocultas + 1 de salida")

# %% 3b.3 Verificación del gradiente
print("\n3b.3 VERIFICACIÓN DEL GRADIENTE (backprop vs diferencias finitas)")
red.media, red.desv = Xtr.mean(0), Xtr.std(0) + 1e-6
rng = np.random.default_rng(0)
j = rng.choice(len(Xtr), 64, replace=False)
Xg = ((Xtr[j] - red.media) / red.desv).astype(np.float64); yg = ytr[j].astype(np.float64)
red.W = [w.astype(np.float64) for w in red.W]; red.b = [b.astype(np.float64) for b in red.b]
p, cache = red._adelante(Xg)
gW, _ = red._atras(p, yg, cache)
peores = []
for capa in range(len(red.W)):
    for _ in range(5):
        a, b = rng.integers(red.W[capa].shape[0]), rng.integers(red.W[capa].shape[1])
        orig, h = red.W[capa][a, b], 1e-5
        red.W[capa][a, b] = orig + h; lp = red._perdida(red._adelante(Xg)[0], yg)
        red.W[capa][a, b] = orig - h; lm = red._perdida(red._adelante(Xg)[0], yg)
        red.W[capa][a, b] = orig
        num, ana = (lp - lm) / (2 * h), gW[capa][a, b]
        peores.append(abs(num - ana) / max(abs(num) + abs(ana), 1e-12))
    print(f"   capa {capa + 1}: error relativo máximo {max(peores[-5:]):.1e}")
print("   " + ("OK: backprop coincide con la derivada numérica" if max(peores) < 1e-4 else "REVISAR: diferencia grande"))

# %% 3b.4 Entrenamiento
print("\n3b.4 ENTRENAMIENTO (cada época recorre todos los mini-lotes: adelante → atrás → Adam)")
red = ma.crear_estimador("red_neuronal", cfg).fit(Xtr, ytr, Xva, yva, verbose=True)
h = red.historia
print(f"   época elegida (mínima pérdida de validación): {red.epoca_elegida}")
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, len(h["perdida_entreno"]) + 1), h["perdida_entreno"], label="entrenamiento (9 eventos)")
ax.plot(range(1, len(h["perdida_validacion"]) + 1), h["perdida_validacion"], label=f"validación ({EV_VAL}, no vista)")
ax.axvline(red.epoca_elegida, color="gray", ls="--", label="pesos guardados")
ax.set_xlabel("época"); ax.set_ylabel("entropía cruzada"); ax.legend(); ax.set_title("GHOST ATLAS · Curva de aprendizaje de la red")
fig.tight_layout(); fig.savefig(OUT / "curva_aprendizaje_red.png", dpi=100); plt.close(fig)

# %% 3b.5 Umbral y prueba
print("\n3b.5 UMBRAL (en recortes completos de validación) Y PRUEBA EN BOLIVIA")
H_va = histogramas(red, inv.loc[inv["evento"] == EV_VAL, "id"])
u, k = ma.elegir_umbral(H_va.sum(0), (0, 1), BINS, cfg["criterio_umbral"])
H_te = histogramas(red, inv.loc[inv["conjunto"] == "prueba", "id"])
H_vi = histogramas(red, inv.loc[(inv["conjunto"] == "entrenamiento") & (inv["evento"] != EV_VAL), "id"].iloc[::4])
res = {n: ma.metricas(*ma.confusion_recortes(H, k).sum(0), BETA) for n, H in
       [("visto (entrenamiento)", H_vi), (f"validación {EV_VAL}", H_va), ("prueba Bolivia", H_te)]}
tabla = pd.DataFrame(res).T[["IoU", f"F{BETA}", "precision", "recall", "MCC", "error_area_pct"]].round(3)
print(f"   umbral elegido: {u:.3f}\n" + tabla.to_string())

# %% 3b.6 Guardar
joblib.dump({"nombre": "red_neuronal", "estimador": red, "umbral": u, "ventana": VENTANA, "caracteristicas": NOMBRES},
            OUT / "agua_red_neuronal.joblib")
(OUT / "resumen_red_neuronal.json").write_text(json.dumps({
    "arquitectura": tam, "parametros": red.n_parametros(), "epocas_corridas": len(h["perdida_entreno"]),
    "epoca_elegida": red.epoca_elegida, "umbral": u, "error_gradiente_max": max(peores),
    "metricas": tabla.to_dict("index")}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
print(f"\nGuardado: {OUT / 'agua_red_neuronal.joblib'} y curva_aprendizaje_red.png")
