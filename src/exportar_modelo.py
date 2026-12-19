"""Exporta la red neuronal entrenada (paso 3b) a modelo_hf/, lista para subir a Hugging Face.

Uso:  python src/exportar_modelo.py
Escribe:
  modelo_hf/pesos.npz      W0, b0, W1, b1, W2, b2 (pesos y sesgos) + media y desv (estandarización)
  modelo_hf/config.json    arquitectura, variables en orden, umbral, cómo se entrenó
  modelo_hf/curva_aprendizaje.png
Y verifica que el paquete (ghost_atlas_agua.py) predice EXACTAMENTE lo mismo que el modelo original.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "modelo_hf"))
import modelos_agua as ma                       # noqa: E402
from ghost_atlas_agua import ModeloAgua         # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cfg = yaml.safe_load((ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
MODELOS = ROOT / cfg["salida"]
DESTINO = ROOT / "modelo_hf"

paq = joblib.load(MODELOS / "agua_red_neuronal.joblib")
red = paq["estimador"]
resumen = json.loads((MODELOS / "resumen_red_neuronal.json").read_text(encoding="utf-8"))
muestras = pd.read_parquet(MODELOS / "muestras_entrenamiento.parquet", columns=["evento"])

# ---------------------------------------------------------------- pesos
pesos = {f"W{i}": W.astype(np.float32) for i, W in enumerate(red.W)}
pesos |= {f"b{i}": b.astype(np.float32) for i, b in enumerate(red.b)}
pesos |= {"media": red.media.astype(np.float32), "desv": red.desv.astype(np.float32)}
np.savez(DESTINO / "pesos.npz", **pesos)

# ---------------------------------------------------------------- configuración
h = cfg["hiperparametros"]["red_neuronal"]
eventos = sorted(set(muestras["evento"]) - {cfg["evento_validacion_red"]})
config = {
    "nombre": "ghost-atlas-agua",
    "tarea": "segmentación binaria de agua por píxel en imágenes Sentinel-2",
    "arquitectura": resumen["arquitectura"],
    "activaciones": ["relu"] * (len(resumen["arquitectura"]) - 2) + ["sigmoide"],
    "parametros": resumen["parametros"],
    "caracteristicas": paq["caracteristicas"],
    "bandas": ma.BANDAS,
    "ventana_contexto": paq["ventana"],
    "umbral": round(float(paq["umbral"]), 4),
    "entrada": "reflectancia 0–1 (DN / 10000); entrenado con Sentinel-2 L1C (techo de atmósfera)",
    "entrenamiento": {
        "datos": "Sen1Floods11 v1.1, recortes etiquetados a mano (HandLabeled S2)",
        "eventos_entrenamiento": eventos,
        "evento_validacion": cfg["evento_validacion_red"],
        "evento_prueba_no_visto": cfg["etiquetas"]["evento_prueba"],
        "pixeles_entrenamiento": int((muestras["evento"] != cfg["evento_validacion_red"]).sum()),
        "muestreo": f"balanceado, hasta {cfg['pixeles_por_clase_y_recorte']} px por clase y recorte",
        "perdida": "entropía cruzada binaria + L2",
        "optimizador": "Adam (beta1 0.9, beta2 0.999)",
        "tasa_aprendizaje": h["lr"], "l2": h["l2"], "lote": h["lote"],
        "epocas_max": h["epocas"], "paciencia": h["paciencia"],
        "epocas_corridas": resumen["epocas_corridas"], "epoca_elegida": resumen["epoca_elegida"],
        "umbral_elegido_en": f"recortes completos de {cfg['evento_validacion_red']}, maximizando IoU",
        "error_verificacion_gradiente": resumen["error_gradiente_max"],
        "semilla": cfg["etiquetas"]["semilla"],
    },
}
(DESTINO / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
shutil.copy(MODELOS / "curva_aprendizaje_red.png", DESTINO / "curva_aprendizaje.png")

# ---------------------------------------------------------------- verificación
m = ModeloAgua.cargar(DESTINO)
X = pd.read_parquet(MODELOS / "muestras_entrenamiento.parquet", columns=paq["caracteristicas"]).to_numpy()[:50_000]
dif = np.abs(m.probabilidad(X) - red.predict_proba(X)[:, 1]).max()
print("Pesos exportados:")
for k, v in pesos.items():
    print(f"   {k:6s} {str(v.shape):10s}")
print(f"Parámetros entrenables: {sum(pesos[k].size for k in pesos if k[0] in 'Wb')}")
print(f"Verificación: diferencia máxima paquete vs. original = {dif:.1e} "
      + ("(OK)" if dif < 1e-5 else "(REVISAR)"))
print(f"Listo: {DESTINO}")
