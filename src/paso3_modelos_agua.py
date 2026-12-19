"""Paso 3 — Modelos de detección de agua y sus métricas.

Compara 6 modelos sobre píxeles etiquetados a mano (Sen1Floods11):
  ndwi_0      NDWI > 0                         (sin aprendizaje, umbral físico)
  mndwi_0     MNDWI > 0                        (sin aprendizaje)
  otsu_ndwi   umbral de Otsu por imagen        (minimiza varianza intra-clase)
  kmeans      K-means k=2 por imagen           (no supervisado)
  logistica   regresión logística balanceada   (supervisado, pérdida convexa)
  rf          random forest                    (supervisado, no lineal)

Validación:
  1) leave-one-event-out sobre los eventos de entrenamiento (cada inundación es un bloque espacial)
  2) prueba final en Bolivia: evento que ningún modelo vio

Uso:  python src/paso3_modelos_agua.py
Salida: data/models/ (métricas CSV/JSON, gráfico, modelos .joblib)
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["blue", "green", "red", "nir", "swir16", "ndwi", "mndwi"]


# =========================================================================== datos
def listar(prefijo):
    items, token = [], None
    while True:
        q = {"prefix": prefijo, "maxResults": 1000}
        if token:
            q["pageToken"] = token
        r = json.load(urllib.request.urlopen(
            "https://storage.googleapis.com/storage/v1/b/sen1floods11/o?" + urllib.parse.urlencode(q), timeout=60))
        items += [i["name"].rsplit("/", 1)[-1] for i in r.get("items", [])]
        token = r.get("nextPageToken")
        if not token:
            return items


def descargar_etiquetas(cfg):
    e = cfg["etiquetas"]
    cache = ROOT / e["cache"]
    cache.mkdir(parents=True, exist_ok=True)
    nombres = listar("v1.1/data/flood_events/HandLabeled/S2Hand/")
    ids = pd.Series([n.replace("_S2Hand.tif", "") for n in nombres])
    eventos = ids.str.split("_").str[0]
    rng = np.random.default_rng(e["semilla"])
    elegidos = []
    for ev, grupo in ids.groupby(eventos):
        g = list(grupo)
        if ev != e["evento_prueba"] and e["max_recortes_por_evento"]:
            g = list(rng.choice(g, size=min(len(g), e["max_recortes_por_evento"]), replace=False))
        elegidos += g
    for i, cid in enumerate(sorted(elegidos), 1):
        for carpeta, sufijo in (("S2Hand", "S2Hand"), ("LabelHand", "LabelHand")):
            destino = cache / f"{cid}_{sufijo}.tif"
            if not destino.exists():
                urllib.request.urlretrieve(f"{e['url_base']}/{carpeta}/{cid}_{sufijo}.tif", destino)
        if i % 25 == 0 or i == len(elegidos):
            print(f"   etiquetas: {i}/{len(elegidos)} recortes")
    return sorted(elegidos)


def indice(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def leer_recorte(cfg, cid):
    cache = ROOT / cfg["etiquetas"]["cache"]
    with rasterio.open(cache / f"{cid}_S2Hand.tif") as src:
        x = src.read().astype(np.float32) / cfg["escala_s1f11"]
    with rasterio.open(cache / f"{cid}_LabelHand.tif") as src:
        y = src.read(1)
    capas = {n: x[i] for n, i in cfg["bandas_s1f11"].items()}
    capas["ndwi"] = indice(capas["green"], capas["nir"])
    capas["mndwi"] = indice(capas["green"], capas["swir16"])
    X = np.stack([capas[f] for f in FEATURES], axis=-1).reshape(-1, len(FEATURES))
    y = y.reshape(-1)
    valido = (y >= 0) & np.isfinite(X).all(axis=1) & (X[:, 1] > 0)   # -1 = sin etiqueta
    return X, y, valido


# =========================================================================== modelos por imagen
def otsu(v, bins=256):
    """Umbral que minimiza la varianza intra-clase: w0·σ0² + w1·σ1² (búsqueda exhaustiva = mínimo global)."""
    v = v[np.isfinite(v)]
    hist, bordes = np.histogram(v, bins=bins, range=(-1, 1))
    p = hist / hist.sum()
    centros = (bordes[:-1] + bordes[1:]) / 2
    w0 = np.cumsum(p); w1 = 1 - w0
    m0 = np.cumsum(p * centros) / np.where(w0 > 0, w0, 1)
    mt = (p * centros).sum()
    m1 = (mt - w0 * m0) / np.where(w1 > 0, w1, 1)
    entre = w0 * w1 * (m0 - m1) ** 2        # maximizar varianza entre clases ≡ minimizar intra-clase
    return centros[np.argmax(entre)]


def kmeans(Z, k=2, n_init=5, max_iter=100, semilla=42, muestra=200_000):
    """K-means de Lloyd en NumPy (sklearn.cluster está bloqueado por la política de Windows).
    Minimiza J = Σ ||x − μ_c(x)||². J baja en cada iteración, pero puede quedar en un mínimo
    local según el inicio: se repite n_init veces (inicio k-means++) y se queda el menor J."""
    rng = np.random.default_rng(semilla)
    S = Z[rng.choice(len(Z), size=min(len(Z), muestra), replace=False)]
    mejor_J, mejor_mu = np.inf, None
    for _ in range(n_init):
        mu = S[[rng.integers(len(S))]]
        for _ in range(1, k):                                   # k-means++
            d2 = ((S[:, None, :] - mu[None]) ** 2).sum(-1).min(1)
            mu = np.vstack([mu, S[rng.choice(len(S), p=d2 / d2.sum())]])
        for _ in range(max_iter):
            asign = ((S[:, None, :] - mu[None]) ** 2).sum(-1).argmin(1)          # paso 1: asignar
            nuevo = np.array([S[asign == c].mean(0) if (asign == c).any() else mu[c] for c in range(k)])
            if np.allclose(nuevo, mu):
                break
            mu = nuevo                                                          # paso 2: recalcular
        J = ((S - mu[asign]) ** 2).sum()
        if J < mejor_J:
            mejor_J, mejor_mu = J, mu
    etiquetas = np.concatenate([((Z[i:i + 500_000, None, :] - mejor_mu[None]) ** 2).sum(-1).argmin(1)
                                for i in range(0, len(Z), 500_000)])
    return etiquetas, mejor_mu


def kmeans_agua(X, semilla):
    """K-means k=2 sobre (NDWI, MNDWI); el grupo con NDWI medio más alto es agua."""
    etiquetas, mu = kmeans(X[:, [5, 6]], semilla=semilla)
    return etiquetas == np.argmax(mu[:, 0])


# =========================================================================== métricas
def metricas(y, p, beta=2):
    y = y.astype(bool); p = p.astype(bool)
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum()); tn = int((~y & ~p).sum())
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fb = (1 + beta**2) * prec * rec / (beta**2 * prec + rec) if prec + rec else 0.0
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2      # acuerdo esperado por azar
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "F1": f1, f"F{beta}": fb,
            "IoU": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "exactitud_global": oa, "kappa": (oa - pe) / (1 - pe) if pe < 1 else 0.0,
            "MCC": (tp * tn - fp * fn) / den if den else 0.0,
            "error_area_pct": 100 * ((tp + fp) - (tp + fn)) / (tp + fn) if tp + fn else np.nan}


# =========================================================================== experimento
def predecir_sin_entrenar(nombre, X, semilla):
    if nombre == "ndwi_0":
        return X[:, 5] > 0
    if nombre == "mndwi_0":
        return X[:, 6] > 0
    if nombre == "otsu_ndwi":
        return X[:, 5] > otsu(X[:, 5])
    if nombre == "kmeans":
        return kmeans_agua(X, semilla)
    raise ValueError(nombre)


def crear_supervisados(cfg):
    rf = cfg["random_forest"]
    return {
        # BCE + L2: convexa -> mínimo global único. class_weight compensa que el agua es minoría.
        "logistica": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, C=1.0)),
        "rf": RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=cfg["etiquetas"]["semilla"], **rf),
    }


def evaluar(cfg, recortes, entrenar_en, probar_en, beta):
    """Entrena supervisados en `entrenar_en`, evalúa todos los modelos en `probar_en` (acumulando la matriz)."""
    rng = np.random.default_rng(cfg["etiquetas"]["semilla"])
    Xs, ys = [], []
    for cid in entrenar_en:
        X, y, v = recortes[cid]
        idx = np.flatnonzero(v)
        idx = rng.choice(idx, size=min(len(idx), cfg["pixeles_por_recorte_entrenamiento"]), replace=False)
        Xs.append(X[idx]); ys.append(y[idx])
    Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
    sup = {n: m.fit(Xtr, ytr) for n, m in crear_supervisados(cfg).items()}

    y_all, preds = [], {n: [] for n in ["ndwi_0", "mndwi_0", "otsu_ndwi", "kmeans", *sup]}
    for cid in probar_en:
        X, y, v = recortes[cid]
        Xv, yv = X[v], y[v]
        if len(yv) < 50:
            continue
        y_all.append(yv)
        for n in ["ndwi_0", "mndwi_0", "otsu_ndwi", "kmeans"]:
            preds[n].append(predecir_sin_entrenar(n, Xv, cfg["etiquetas"]["semilla"]))
        for n, m in sup.items():
            preds[n].append(m.predict(Xv).astype(bool))
    y_all = np.concatenate(y_all)
    return {n: metricas(y_all, np.concatenate(p), beta) for n, p in preds.items()}, sup


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
    beta = cfg["beta_f"]
    out = ROOT / cfg["salida"]
    out.mkdir(parents=True, exist_ok=True)

    print("1/4 Etiquetas Sen1Floods11")
    ids = descargar_etiquetas(cfg)
    recortes = {cid: leer_recorte(cfg, cid) for cid in ids}
    evento = {cid: cid.split("_")[0] for cid in ids}
    prueba = cfg["etiquetas"]["evento_prueba"]
    entrenamiento = [c for c in ids if evento[c] != prueba]
    eventos_tr = sorted({evento[c] for c in entrenamiento})
    agua_pct = 100 * np.mean(np.concatenate([recortes[c][1][recortes[c][2]] for c in ids]))
    print(f"   {len(ids)} recortes, {len(eventos_tr)} eventos de entrenamiento, prueba = {prueba}, agua = {agua_pct:.1f}% de píxeles")

    print("2/4 Validación cruzada leave-one-event-out")
    filas = []
    for ev in eventos_tr:
        res, _ = evaluar(cfg, recortes, [c for c in entrenamiento if evento[c] != ev],
                         [c for c in entrenamiento if evento[c] == ev], beta)
        filas += [{"evento_validacion": ev, "modelo": n, **m} for n, m in res.items()]
        print(f"   {ev:10s} IoU: " + " ".join(f"{n}={m['IoU']:.2f}" for n, m in res.items()))
    cv = pd.DataFrame(filas)
    cv.to_csv(out / "metricas_cv_por_evento.csv", index=False)
    resumen_cv = cv.groupby("modelo")[["IoU", f"F{beta}", "precision", "recall", "kappa", "MCC", "error_area_pct"]] \
                   .agg(["mean", "std"]).round(3)

    print(f"3/4 Prueba final en {prueba} (no vista)")
    test, sup = evaluar(cfg, recortes, entrenamiento, [c for c in ids if evento[c] == prueba], beta)
    test_df = pd.DataFrame(test).T.reset_index(names="modelo")
    test_df.to_csv(out / f"metricas_prueba_{prueba.lower()}.csv", index=False)
    for n, m in sup.items():
        joblib.dump(m, out / f"agua_{n}.joblib")
    coef = sup["logistica"][-1].coef_[0]
    pesos = dict(zip(FEATURES, np.round(coef, 3)))

    print("4/4 Gráfico y resumen")
    orden = test_df.sort_values("IoU")["modelo"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    cvm = cv.groupby("modelo")["IoU"].agg(["mean", "std"]).loc[orden]
    ax[0].barh(orden, cvm["mean"], xerr=cvm["std"], color="#8aa4c8")
    ax[0].set_title("IoU validación cruzada por evento (media ± desv.)"); ax[0].set_xlim(0, 1)
    t = test_df.set_index("modelo").loc[orden]
    y = np.arange(len(orden))
    ax[1].barh(y - 0.2, t["IoU"], 0.4, label="IoU", color="#1f5fa8")
    ax[1].barh(y + 0.2, t[f"F{beta}"], 0.4, label=f"F{beta}", color="#e4572e")
    ax[1].set_yticks(y, orden); ax[1].set_xlim(0, 1); ax[1].legend()
    ax[1].set_title(f"Prueba en {prueba} (evento no visto)")
    fig.suptitle("GHOST ATLAS · Modelos de agua")
    fig.tight_layout(); fig.savefig(out / "comparacion_modelos.png", dpi=100)

    mejor = test_df.sort_values(["IoU", f"F{beta}"], ascending=False).iloc[0]["modelo"]
    resumen = {
        "recortes": len(ids), "eventos_entrenamiento": eventos_tr, "evento_prueba": prueba,
        "pct_pixeles_agua": round(agua_pct, 2), "mejor_modelo_prueba": mejor,
        "prueba": test_df.set_index("modelo")[["IoU", f"F{beta}", "precision", "recall", "kappa", "MCC",
                                                "exactitud_global", "error_area_pct"]].round(3).to_dict("index"),
        "coeficientes_logistica_estandarizados": pesos,
        "nota": "Sen1Floods11 S2 es L1C (techo de atmósfera); La Mojana es L2A (superficie): hay cambio de dominio.",
    }
    (out / "resumen_modelos.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\nValidación cruzada (media/desv):\n", resumen_cv.to_string())
    print(f"\nPrueba en {prueba}:\n", test_df.set_index("modelo")[["IoU", f"F{beta}", "precision", "recall", "kappa", "MCC", "exactitud_global", "error_area_pct"]].round(3).to_string())
    print("\nCoeficientes logística (estandarizados):", pesos)
    print("Mejor modelo en prueba:", mejor)


if __name__ == "__main__":
    main()
