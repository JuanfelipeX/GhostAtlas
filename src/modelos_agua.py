"""Biblioteca del paso 3: detección de agua con píxeles etiquetados a mano.

Cada sección es una etapa del proceso. El script paso3_modelos_agua.py las llama en orden y
muestra lo que sale de cada una. La metodología está en docs/metodologia_modelos.md.

  A. Carga de datos            listar_recortes · descargar_recortes · cargar_recorte · inventario
  B. División                  dividir_por_evento
  C. Características           calcular_caracteristicas
  D. Muestras de entrenamiento muestrear_pixeles
  E. Modelos                   CATALOGO · entrenar · puntajes
  F. Evaluación                histograma · confusion_por_umbral · elegir_umbral
  G. Métricas                  metricas · bootstrap_por_recorte
  H. Imagen nueva              predecir_imagen
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
BANDAS = ["blue", "green", "red", "nir", "swir16"]          # las 5 que también tiene La Mojana
BUCKET = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"


# =========================================================================== A. CARGA DE DATOS
def listar_recortes(cfg):
    """Lista los recortes etiquetados a mano que existen en Sen1Floods11. Devuelve id y evento."""
    nombres, token = [], None
    while True:
        q = {"prefix": "v1.1/data/flood_events/HandLabeled/S2Hand/", "maxResults": 1000}
        if token:
            q["pageToken"] = token
        r = json.load(urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(q)}", timeout=60))
        nombres += [i["name"].rsplit("/", 1)[-1] for i in r.get("items", [])]
        token = r.get("nextPageToken")
        if not token:
            break
    ids = [n.replace("_S2Hand.tif", "") for n in nombres]
    return pd.DataFrame({"id": ids, "evento": [i.split("_")[0] for i in ids]})


def elegir_recortes(cfg, todos):
    """Toma hasta N recortes por evento (al azar, con semilla). El evento de prueba se toma completo."""
    e = cfg["etiquetas"]
    rng = np.random.default_rng(e["semilla"])
    partes = []
    for ev, g in todos.groupby("evento"):
        n = e["max_recortes_por_evento"]
        if ev != e["evento_prueba"] and n and len(g) > n:
            g = g.iloc[np.sort(rng.choice(len(g), n, replace=False))]
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def descargar_recortes(cfg, ids):
    """Descarga imagen (S2Hand) y etiqueta (LabelHand) de cada recorte. Lo que ya existe no se baja."""
    cache = ROOT / cfg["etiquetas"]["cache"]
    cache.mkdir(parents=True, exist_ok=True)
    nuevos = 0
    for cid in ids:
        for carpeta in ("S2Hand", "LabelHand"):
            destino = cache / f"{cid}_{carpeta}.tif"
            if not destino.exists():
                urllib.request.urlretrieve(f"{cfg['etiquetas']['url_base']}/{carpeta}/{cid}_{carpeta}.tif", destino)
                nuevos += 1
    return nuevos


def cargar_recorte(cfg, cid):
    """Lee un recorte de 512×512 píxeles (10 m).

    Devuelve
      capas    dict banda -> matriz 2D de reflectancia (0–1); NaN donde la imagen no tiene dato
      etiqueta matriz 2D: 1 agua · 0 no agua · -1 sin etiqueta (nube o fuera de la zona revisada)
    """
    cache = ROOT / cfg["etiquetas"]["cache"]
    with rasterio.open(cache / f"{cid}_S2Hand.tif") as src:
        x = src.read().astype(np.float32)
    with rasterio.open(cache / f"{cid}_LabelHand.tif") as src:
        etiqueta = src.read(1).astype(np.int16)
    sin_dato = (x == 0).all(axis=0)
    capas = {b: np.where(sin_dato, np.nan, x[i] / cfg["escala_s1f11"]) for b, i in cfg["bandas_s1f11"].items()}
    return capas, etiqueta


def mascara_valida(capas, etiqueta=None):
    """Píxeles utilizables: todas las bandas con dato y, si hay etiqueta, etiquetados (0 o 1)."""
    v = np.all([np.isfinite(capas[b]) & (capas[b] > 0) for b in BANDAS], axis=0)
    return v if etiqueta is None else v & (etiqueta >= 0)


def inventario(cfg, recortes):
    """Una fila por recorte: cuántos píxeles tiene etiquetados y qué parte es agua."""
    filas = []
    for cid, ev in zip(recortes["id"], recortes["evento"]):
        capas, y = cargar_recorte(cfg, cid)
        v = mascara_valida(capas, y)
        filas.append({"id": cid, "evento": ev, "px_total": y.size, "px_etiquetados": int(v.sum()),
                      "px_agua": int((v & (y == 1)).sum())})
    inv = pd.DataFrame(filas)
    inv["pct_etiquetado"] = 100 * inv["px_etiquetados"] / inv["px_total"]
    inv["pct_agua"] = 100 * inv["px_agua"] / inv["px_etiquetados"].clip(lower=1)
    return inv


# =========================================================================== B. DIVISIÓN
def dividir_por_evento(inv, evento_prueba):
    """Divide por evento de inundación, nunca por píxel.

    Píxeles vecinos se parecen (autocorrelación espacial): si un recorte aporta píxeles a
    entrenamiento y a prueba, el modelo se evalúa sobre casi lo mismo que vio. Por eso:
      prueba        = un evento completo que no se toca hasta el final (Bolivia)
      entrenamiento = los demás eventos; la validación cruzada deja un evento fuera cada vez
    """
    inv = inv.copy()
    inv["conjunto"] = np.where(inv["evento"] == evento_prueba, "prueba", "entrenamiento")
    inv["pliegue"] = np.where(inv["conjunto"] == "prueba", "-", inv["evento"])
    return inv


# =========================================================================== C. CARACTERÍSTICAS
def _indice(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def _media_desv_local(x, valido, ventana):
    """Media y desviación en una ventana cuadrada, ignorando píxeles sin dato."""
    m = valido & np.isfinite(x)
    x0 = np.where(m, x, 0).astype(np.float64)
    den = uniform_filter(m.astype(np.float64), ventana)
    with np.errstate(divide="ignore", invalid="ignore"):
        media = uniform_filter(x0, ventana) / den
        var = uniform_filter(x0 ** 2, ventana) / den - media ** 2
    return media.astype(np.float32), np.sqrt(np.clip(var, 0, None)).astype(np.float32)


def nombres_caracteristicas(ventana):
    pixel = BANDAS + ["ndwi", "mndwi", "ndvi"]
    contexto = [f"{i}_{s}{ventana}" for i in ("ndwi", "mndwi") for s in ("media", "desv")]
    return pixel, contexto


def calcular_caracteristicas(capas, valido, ventana):
    """Convierte una imagen en una tabla: una fila por píxel válido, una columna por característica.

      bandas    reflectancia de azul, verde, rojo, NIR y SWIR1
      índices   NDWI  = (verde − NIR) / (verde + NIR)    agua abierta > 0
                MNDWI = (verde − SWIR1) / (verde + SWIR1) mejor con agua turbia
                NDVI  = (NIR − rojo) / (NIR + rojo)      vegetación (agua < 0)
      contexto  media y desviación de NDWI y MNDWI en una ventana: el píxel deja de verse solo

    Devuelve F (n_validos × n_caracteristicas, float32) y la lista de nombres.
    """
    d = dict(capas)
    d["ndwi"] = _indice(d["green"], d["nir"])
    d["mndwi"] = _indice(d["green"], d["swir16"])
    d["ndvi"] = _indice(d["nir"], d["red"])
    for i in ("ndwi", "mndwi"):
        d[f"{i}_media{ventana}"], d[f"{i}_desv{ventana}"] = _media_desv_local(d[i], valido, ventana)
    pixel, contexto = nombres_caracteristicas(ventana)
    nombres = pixel + contexto
    F = np.stack([d[n][valido] for n in nombres], axis=1).astype(np.float32)
    return np.nan_to_num(F, nan=0.0), nombres


# =========================================================================== D. MUESTRAS DE ENTRENAMIENTO
def muestrear_pixeles(cfg, inv, n_por_clase, ventana, semilla):
    """Toma hasta n píxeles de agua y n de no agua de cada recorte de entrenamiento.

    Muestreo balanceado: el agua es ~11 % de los píxeles; sin balancear, un modelo que diga
    "nunca hay agua" ya acierta el 89 %. Balancear cambia la proporción a priori, así que las
    probabilidades salen infladas hacia agua; eso se corrige después eligiendo el umbral con
    validación cruzada (sección F), no dejándolo en 0,5.
    """
    rng = np.random.default_rng(semilla)
    Xs, ys, grupos, recs = [], [], [], []
    for cid, ev in inv.loc[inv["conjunto"] == "entrenamiento", ["id", "evento"]].itertuples(index=False):
        capas, y = cargar_recorte(cfg, cid)
        v = mascara_valida(capas, y)
        F, nombres = calcular_caracteristicas(capas, v, ventana)
        yv = y[v]
        for clase in (0, 1):
            idx = np.flatnonzero(yv == clase)
            if len(idx) > n_por_clase:
                idx = rng.choice(idx, n_por_clase, replace=False)
            Xs.append(F[idx]); ys.append(np.full(len(idx), clase, np.int8))
            grupos += [ev] * len(idx); recs += [cid] * len(idx)
    muestras = pd.DataFrame(np.vstack(Xs), columns=nombres)
    muestras["agua"] = np.concatenate(ys)
    muestras["evento"] = grupos
    muestras["recorte"] = recs
    return muestras


# =========================================================================== E. MODELOS
# Cada modelo produce un PUNTAJE por píxel; "agua" = puntaje ≥ umbral.
#   umbral numérico -> fijo de antemano · None -> se elige con validación cruzada (sección F)
CATALOGO = {
    # Reglas físicas: no aprenden nada de las etiquetas.
    "ndwi_0":        {"tipo": "regla", "variable": "ndwi", "umbral": 0.0, "rango": (-1, 1)},
    "mndwi_0":       {"tipo": "regla", "variable": "mndwi", "umbral": 0.0, "rango": (-1, 1)},
    # La misma regla, pero el umbral se aprende: un modelo supervisado de 1 parámetro.
    "ndwi_umbral":   {"tipo": "regla", "variable": "ndwi", "umbral": None, "rango": (-1, 1)},
    # No supervisados: separan cada imagen en 2 grupos sin mirar etiquetas.
    "otsu_ndwi":     {"tipo": "no_supervisado", "metodo": "otsu", "umbral": 0.5, "rango": (0, 1)},
    "kmeans":        {"tipo": "no_supervisado", "metodo": "kmeans", "umbral": 0.5, "rango": (0, 1)},
    # Supervisados: aprenden de los píxeles etiquetados.
    "logistica":     {"tipo": "supervisado", "variables": "todas", "umbral": None, "rango": (0, 1)},
    "rf":            {"tipo": "supervisado", "variables": "todas", "umbral": None, "rango": (0, 1)},
    "hgb":           {"tipo": "supervisado", "variables": "todas", "umbral": None, "rango": (0, 1)},
    # Ablación: el mismo hgb sin las variables de contexto, para medir cuánto aportan.
    "hgb_sin_contexto": {"tipo": "supervisado", "variables": "pixel", "umbral": None, "rango": (0, 1)},
    # Red neuronal con backprop explícito (sección I). Se entrena en paso3b_red_neuronal.py.
    "red_neuronal":  {"tipo": "supervisado", "variables": "todas", "umbral": None, "rango": (0, 1)},
}


def crear_estimador(nombre, cfg):
    h = cfg["hiperparametros"]
    semilla = cfg["etiquetas"]["semilla"]
    if nombre == "logistica":
        # Pérdida: entropía cruzada + penalización L2. Es convexa: un único mínimo global.
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if nombre == "rf":
        return RandomForestClassifier(n_jobs=-1, random_state=semilla, **h["rf"])
    if nombre.startswith("hgb"):
        return HistGradientBoostingClassifier(random_state=semilla, **h["hgb"])
    if nombre == "red_neuronal":
        return RedNeuronal(semilla=semilla, **h.get("red_neuronal", {}))
    raise ValueError(nombre)


def columnas_modelo(spec, nombres, ventana):
    if spec.get("variables") == "pixel":
        return nombres_caracteristicas(ventana)[0]
    return nombres


def entrenar(nombre, cfg, muestras, nombres, ventana):
    """Ajusta un modelo supervisado. Reglas y no supervisados no se entrenan (devuelve None)."""
    spec = CATALOGO[nombre]
    if spec["tipo"] != "supervisado":
        return None
    cols = columnas_modelo(spec, nombres, ventana)
    return crear_estimador(nombre, cfg).fit(muestras[cols].to_numpy(), muestras["agua"].to_numpy())


def otsu(v, bins=256, rango=(-1, 1)):
    """Umbral que maximiza la varianza ENTRE clases (equivale a minimizar la varianza DENTRO de
    cada clase). Prueba todos los cortes del histograma: el óptimo es global. Supone que hay dos
    grupos; si la imagen no tiene agua, igual parte en dos y marca tierra como agua."""
    hist, bordes = np.histogram(v, bins=bins, range=rango)
    p = hist / max(hist.sum(), 1)
    c = (bordes[:-1] + bordes[1:]) / 2
    w0 = np.cumsum(p); w1 = 1 - w0
    m0 = np.cumsum(p * c) / np.where(w0 > 0, w0, 1)
    m1 = ((p * c).sum() - w0 * m0) / np.where(w1 > 0, w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def kmeans(Z, k=2, n_init=5, max_iter=100, semilla=42, muestra=100_000):
    """K-means de Lloyd en NumPy (sklearn.cluster está bloqueado por la política de Windows).
    Minimiza J = Σ ||x − μ_c(x)||²: asignar al centro más cercano, recalcular centros, repetir.
    J baja en cada paso pero puede quedar en un mínimo local: se repite n_init veces."""
    rng = np.random.default_rng(semilla)
    S = Z[rng.choice(len(Z), size=min(len(Z), muestra), replace=False)]
    mejor_J, mejor_mu = np.inf, None
    for _ in range(n_init):
        mu = S[[rng.integers(len(S))]]
        for _ in range(1, k):                                         # inicio k-means++
            d2 = ((S[:, None, :] - mu[None]) ** 2).sum(-1).min(1)
            mu = np.vstack([mu, S[rng.choice(len(S), p=d2 / d2.sum())]]) if d2.sum() > 0 else np.vstack([mu, mu])
        for _ in range(max_iter):
            asign = ((S[:, None, :] - mu[None]) ** 2).sum(-1).argmin(1)
            nuevo = np.array([S[asign == c].mean(0) if (asign == c).any() else mu[c] for c in range(k)])
            if np.allclose(nuevo, mu):
                break
            mu = nuevo
        J = ((S - mu[asign]) ** 2).sum()
        if J < mejor_J:
            mejor_J, mejor_mu = J, mu
    etiquetas = np.concatenate([((Z[i:i + 500_000, None, :] - mejor_mu[None]) ** 2).sum(-1).argmin(1)
                                for i in range(0, len(Z), 500_000)])
    return etiquetas, mejor_mu


def puntajes(nombre, estimador, F, nombres, ventana, semilla=42):
    """Puntaje de agua para cada fila de F (todos los píxeles válidos de UNA imagen)."""
    spec = CATALOGO[nombre]
    if len(F) == 0:                                   # imagen sin píxeles válidos (toda nube o sin dato)
        return np.zeros(0, np.float32)
    if spec["tipo"] == "regla":
        return F[:, nombres.index(spec["variable"])]
    if spec["tipo"] == "no_supervisado":
        ndwi = F[:, nombres.index("ndwi")]
        if spec["metodo"] == "otsu":
            return (ndwi > otsu(ndwi)).astype(np.float32)
        Z = F[:, [nombres.index("ndwi"), nombres.index("mndwi")]]
        etq, mu = kmeans(Z, semilla=semilla)
        return (etq == np.argmax(mu[:, 0])).astype(np.float32)
    cols = [nombres.index(c) for c in columnas_modelo(spec, nombres, ventana)]
    return np.concatenate([estimador.predict_proba(F[i:i + 500_000, cols])[:, 1]
                           for i in range(0, len(F), 500_000)]).astype(np.float32)


# =========================================================================== F. EVALUACIÓN
def histograma(score, y, rango, bins):
    """Cuenta píxeles por intervalo de puntaje, separando agua y no agua: (2, bins).
    Con esto se obtiene la matriz de confusión para CUALQUIER umbral sin volver a predecir."""
    s = np.clip(score, *rango)
    h0, _ = np.histogram(s[y == 0], bins=bins, range=rango)
    h1, _ = np.histogram(s[y == 1], bins=bins, range=rango)
    return np.stack([h0, h1]).astype(np.int64)


def bordes(rango, bins):
    return np.linspace(rango[0], rango[1], bins + 1)[:-1]


def confusion_por_umbral(h):
    """Para cada umbral t = borde k del histograma, agua si puntaje ≥ t. Devuelve TP, FP, FN, TN (vectores)."""
    no_agua, agua = h[..., 0, :], h[..., 1, :]
    tp = np.cumsum(agua[..., ::-1], axis=-1)[..., ::-1]
    fp = np.cumsum(no_agua[..., ::-1], axis=-1)[..., ::-1]
    return tp, fp, agua.sum(-1, keepdims=True) - tp, no_agua.sum(-1, keepdims=True) - fp


def indice_umbral(umbral, rango, bins):
    return int(np.argmin(np.abs(bordes(rango, bins) - umbral)))


def elegir_umbral(h_total, rango, bins, criterio="IoU"):
    """Umbral que maximiza el criterio sobre las predicciones FUERA DE PLIEGUE (validación cruzada)."""
    tp, fp, fn, tn = confusion_por_umbral(h_total)
    with np.errstate(divide="ignore", invalid="ignore"):
        if criterio == "IoU":
            valor = tp / (tp + fp + fn)
        else:                                               # F-beta, p. ej. "F2"
            b2 = float(criterio[1:]) ** 2
            valor = (1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp)
    k = int(np.nanargmax(valor))
    return float(bordes(rango, bins)[k]), k


# =========================================================================== G. MÉTRICAS
def metricas(tp, fp, fn, tn, beta=2):
    """Métricas de la matriz de confusión (agua = clase positiva)."""
    tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    oa = (tp + tn) / n if n else 0.0
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "IoU": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        f"F{beta}": (1 + beta ** 2) * tp / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp) if tp else 0.0,
        "F1": 2 * tp / (2 * tp + fn + fp) if tp else 0.0,
        "precision": prec, "recall": rec,
        "kappa": (oa - pe) / (1 - pe) if pe < 1 else 0.0,
        "MCC": (tp * tn - fp * fn) / den if den else 0.0,
        "exactitud_global": oa,
        "error_area_pct": 100 * ((tp + fp) - (tp + fn)) / (tp + fn) if tp + fn else np.nan,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def confusion_recortes(h_recortes, k):
    """Matriz de confusión de cada recorte al umbral k: arreglo (n_recortes, 4) = TP, FP, FN, TN."""
    tp, fp, fn, tn = confusion_por_umbral(h_recortes)
    return np.stack([tp[:, k], fp[:, k], fn[:, k], tn[:, k]], axis=1)


def bootstrap_por_recorte(conf_por_modelo, n=1000, semilla=42):
    """Intervalo de confianza del 95 % del IoU, remuestreando RECORTES (no píxeles).

    Los píxeles de un recorte no son independientes; la unidad independiente es el recorte.
    Se usan los mismos remuestreos para todos los modelos (bootstrap pareado), así que también
    se puede decir con qué frecuencia un modelo le gana a otro.
    """
    rng = np.random.default_rng(semilla)
    nombres = list(conf_por_modelo)
    n_rec = len(next(iter(conf_por_modelo.values())))
    idx = rng.integers(0, n_rec, size=(n, n_rec))
    iou = {}
    for m in nombres:
        s = conf_por_modelo[m][idx].sum(axis=1)                       # (n, 4)
        with np.errstate(divide="ignore", invalid="ignore"):
            iou[m] = s[:, 0] / (s[:, 0] + s[:, 1] + s[:, 2])
    return pd.DataFrame(iou)


# =========================================================================== I. RED NEURONAL (backprop explícito)
class RedNeuronal:
    """Perceptrón multicapa escrito a mano: cada paso del entrenamiento está a la vista.

    Arquitectura (por defecto 12 → 16 → 8 → 1):
      entrada x (12 características estandarizadas)
      capa 1  z1 = x·W1 + b1     a1 = ReLU(z1)
      capa 2  z2 = a1·W2 + b2    a2 = ReLU(z2)
      salida  z3 = a2·W3 + b3    p  = σ(z3)   probabilidad de agua
    Pérdida: entropía cruzada binaria + L2
      L = −mean[y·log p + (1−y)·log(1−p)] + (λ/2)·Σ||W||²
    Optimizador: Adam en mini-lotes. Parada temprana con la pérdida de VALIDACIÓN.
    """

    def __init__(self, ocultas=(16, 8), lr=1e-3, l2=1e-4, lote=1024, epocas=60, paciencia=8, semilla=42):
        self.ocultas, self.lr, self.l2, self.lote = ocultas, lr, l2, lote
        self.epocas, self.paciencia, self.semilla = epocas, paciencia, semilla
        self.historia = {"perdida_entreno": [], "perdida_validacion": []}

    # ---- inicialización He: varianza 2/n_entrada, adecuada para ReLU
    def _iniciar(self, n_in):
        rng = np.random.default_rng(self.semilla)
        tam = [n_in, *self.ocultas, 1]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(tam[:-1], tam[1:])]
        self.b = [np.zeros(b, np.float32) for b in tam[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]          # momentos de Adam
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def n_parametros(self):
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))

    # ---- PASO HACIA ADELANTE: guarda z y a de cada capa (los necesita el paso hacia atrás)
    def _adelante(self, X):
        a, cache = X, []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            cache.append((a, z))
            a = np.maximum(z, 0) if i < len(self.W) - 1 else 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return a[:, 0], cache

    def _perdida(self, p, y):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W))

    # ---- BACKPROPAGATION: regla de la cadena desde la pérdida hacia la entrada
    def _atras(self, p, y, cache):
        n = len(y)
        dz = ((p - y) / n)[:, None].astype(p.dtype)      # ∂L/∂z_salida: con sigmoide + entropía cruzada es (p − y)
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            a_prev, z_prev = cache[i]
            gW.insert(0, a_prev.T @ dz + self.l2 * self.W[i])   # ∂L/∂W = a_anterior^T · δ  (+ término L2)
            gb.insert(0, dz.sum(0))                             # ∂L/∂b = Σ δ
            if i > 0:
                da = dz @ self.W[i].T                           # el error viaja a la capa anterior
                dz = da * (cache[i - 1][1] > 0)                 # ReLU'(z) = 1 si z > 0, si no 0
        return gW, gb

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for j, (p, g) in enumerate(zip(params, grads)):
            self.m[j] = b1 * self.m[j] + (1 - b1) * g
            self.v[j] = b2 * self.v[j] + (1 - b2) * g * g
            mh = self.m[j] / (1 - b1 ** self.t); vh = self.v[j] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + eps)

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        X = np.asarray(X, np.float32); y = np.asarray(y, np.float32)
        self.media, self.desv = X.mean(0), X.std(0) + 1e-6
        Xs = (X - self.media) / self.desv
        if X_val is None:                                   # sin validación externa: 10 % al azar solo para parar
            rng = np.random.default_rng(self.semilla); idx = rng.permutation(len(Xs)); corte = len(Xs) // 10
            X_val, y_val, Xs, y = Xs[idx[:corte]], y[idx[:corte]], Xs[idx[corte:]], y[idx[corte:]]
        else:
            X_val = (np.asarray(X_val, np.float32) - self.media) / self.desv; y_val = np.asarray(y_val, np.float32)
        self._iniciar(Xs.shape[1])
        rng = np.random.default_rng(self.semilla)
        mejor, sin_mejora, mejores = np.inf, 0, None
        for ep in range(self.epocas):
            orden = rng.permutation(len(Xs))
            for i in range(0, len(Xs), self.lote):
                j = orden[i:i + self.lote]
                p, cache = self._adelante(Xs[j])             # 1. adelante
                gW, gb = self._atras(p, y[j], cache)          # 2. atrás (gradientes)
                self._adam(gW + gb)                           # 3. actualizar pesos
            pe = self._perdida(self._adelante(Xs[:200_000])[0], y[:200_000])
            pv = self._perdida(self._adelante(X_val)[0], y_val)
            self.historia["perdida_entreno"].append(pe); self.historia["perdida_validacion"].append(pv)
            if verbose:
                print(f"   época {ep + 1:3d}  pérdida entreno {pe:.4f}  validación {pv:.4f}")
            if pv < mejor - 1e-4:
                mejor, sin_mejora = pv, 0
                mejores = ([w.copy() for w in self.W], [b.copy() for b in self.b])
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    if verbose:
                        print(f"   parada temprana: {self.paciencia} épocas sin mejorar la validación")
                    break
        self.W, self.b = mejores
        self.epoca_elegida = int(np.argmin(self.historia["perdida_validacion"]) + 1)
        return self

    def predict_proba(self, X):
        p, _ = self._adelante((np.asarray(X, np.float32) - self.media) / self.desv)
        return np.stack([1 - p, p], axis=1)

    def gradiente_entrada(self, X):
        """∂p/∂x: cuánto sube la probabilidad de agua si una variable sube 1 desviación estándar.

        Es el mismo backprop de _atras, pero empieza en p (no en la pérdida) y llega hasta la
        entrada en vez de quedarse en los pesos:
          ∂p/∂z_salida = p(1−p)          (derivada de la sigmoide)
          δ_k = (δ_{k+1}·W_{k+1}ᵀ) ⊙ ReLU'(z_k)
          ∂p/∂x = δ_1·W_1ᵀ
        Signo + : la variable empuja hacia "agua". Cerca de p = 0 o p = 1 la sigmoide se satura y
        el gradiente tiende a 0 (el modelo ya está seguro); por eso conviene mirarlo cerca del umbral.
        """
        p, cache = self._adelante((np.asarray(X, np.float32) - self.media) / self.desv)
        d = (p * (1 - p))[:, None]
        for i in reversed(range(len(self.W))):
            d = d @ self.W[i].T
            if i > 0:
                d = d * (cache[i - 1][1] > 0)
        return d, p                     # d está en unidades de "por 1 desviación estándar"


# =========================================================================== J. FIGURAS
def color_real(capas):
    """RGB con resta de objeto oscuro: a cada banda se le resta su 1 % más oscuro (la neblina de la
    atmósfera, que tiñe todo de azul-verde) y las tres se escalan con un mismo máximo, para no deformar
    el balance de color."""
    rgb = np.dstack([capas[b] - np.nanpercentile(capas[b], 1) for b in ("red", "green", "blue")])
    hi = np.nanpercentile(rgb, 99)
    return np.nan_to_num(np.clip(rgb / max(hi, 1e-6), 0, 1) ** 0.8)


def figura_caracteristicas(cfg, cid, ventana, ruta):
    """Panel de un recorte: color real, etiqueta y las variables que ve el modelo."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    capas, y = cargar_recorte(cfg, cid)
    v = mascara_valida(capas)
    F, nombres = calcular_caracteristicas(capas, v, ventana)

    def img(col):
        out = np.full(v.shape, np.nan, np.float32)
        out[v] = F[:, nombres.index(col)]
        return out

    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    ax[0, 0].imshow(color_real(capas)); ax[0, 0].set_title(f"Color real · {cid}")
    ax[0, 1].imshow(y + 1, cmap=ListedColormap(["#bdbdbd", "#e9e4d4", "#1f5fa8"]), vmin=0, vmax=2, interpolation="nearest")
    ax[0, 1].set_title("Etiqueta a mano: azul agua · beige no agua · gris sin etiqueta")
    paneles = [(ax[0, 2], "ndwi", "RdBu", (-0.6, 0.6), "NDWI: azul > 0 = agua abierta"),
               (ax[1, 0], "mndwi", "RdBu", (-0.6, 0.6), "MNDWI: azul > 0 = agua (también turbia)"),
               (ax[1, 1], f"ndwi_media{ventana}", "RdBu", (-0.6, 0.6), f"NDWI promedio {ventana}×{ventana}: suaviza"),
               (ax[1, 2], f"ndwi_desv{ventana}", "magma", (0, 0.3), f"Desviación NDWI {ventana}×{ventana}: brilla en BORDES")]
    for a, col, cm, lim, t in paneles:
        im = a.imshow(img(col), cmap=cm, vmin=lim[0], vmax=lim[1]); a.set_title(t)
        fig.colorbar(im, ax=a, fraction=0.046)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("GHOST ATLAS · Lo que ve el modelo en cada píxel (escala de color: −0,6 a 0,6 en índices)")
    fig.tight_layout(); fig.savefig(ruta, dpi=90); plt.close(fig)


# =========================================================================== H. IMAGEN NUEVA
def predecir_imagen(paquete, capas, valido):
    """Aplica un modelo guardado (paso 3) a una imagen completa. Devuelve la máscara de agua 2D."""
    F, nombres = calcular_caracteristicas(capas, valido, paquete["ventana"])
    s = puntajes(paquete["nombre"], paquete["estimador"], F, nombres, paquete["ventana"])
    agua = np.zeros(valido.shape, bool)
    agua[valido] = s >= paquete["umbral"]
    return agua
