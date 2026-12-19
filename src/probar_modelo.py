"""Probar a mano un modelo guardado por el paso 3 (o 3b).

Comandos:
  python src/probar_modelo.py listar
      recortes disponibles, marcando cuáles vio el modelo (entrenamiento) y cuáles no (Bolivia)

  python src/probar_modelo.py recorte --modelo hgb --id Bolivia_103757
      métricas de UN recorte + imagen: color real · etiqueta · predicción · errores

  python src/probar_modelo.py visto-vs-no-visto --modelo hgb
      mismas métricas en recortes que el modelo vio y en los que nunca vio

  python src/probar_modelo.py problemas --modelo hgb
      8 pruebas en vivo de cosas que pueden salir mal (ver docs/metodologia_modelos.md, sección 11)

Salida de imágenes: data/models/pruebas/
"""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modelos_agua as ma

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 160)
CFG = yaml.safe_load((ma.ROOT / "config" / "satelite.yaml").read_text(encoding="utf-8"))["modelos"]
OUT = ma.ROOT / CFG["salida"]
PRUEBAS = OUT / "pruebas"
COLS = ["IoU", "F2", "precision", "recall", "MCC", "error_area_pct"]


def cargar(modelo):
    ruta = OUT / f"agua_{modelo}.joblib"
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}. Corre primero python src/paso3_modelos_agua.py")
    return joblib.load(ruta)


def inventario():
    inv = ma.dividir_por_evento(pd.read_csv(OUT / "inventario_recortes.csv"), CFG["etiquetas"]["evento_prueba"])
    inv["visto_por_el_modelo"] = inv["conjunto"] == "entrenamiento"
    return inv


def predecir(paq, cid, transformar=None, umbral=None):
    """Devuelve capas, etiqueta, máscara válida y predicción de agua para un recorte."""
    capas, y = ma.cargar_recorte(CFG, cid)
    if transformar:
        capas = transformar(capas)
    v = ma.mascara_valida(capas, y)
    F, nombres = ma.calcular_caracteristicas(capas, v, paq["ventana"])
    s = ma.puntajes(paq["nombre"], paq["estimador"], F, nombres, paq["ventana"])
    pred = np.zeros(y.shape, bool)
    pred[v] = s >= (paq["umbral"] if umbral is None else umbral)
    return capas, y, v, pred


def confusion(y, v, pred):
    yy, pp = y[v] == 1, pred[v]
    return np.array([(yy & pp).sum(), (~yy & pp).sum(), (yy & ~pp).sum(), (~yy & ~pp).sum()])


def evaluar(paq, ids, **kw):
    total = sum(confusion(*predecir(paq, c, **kw)[1:]) for c in ids)
    return ma.metricas(*total)


# --------------------------------------------------------------------------- comandos
def cmd_listar(_):
    inv = inventario()
    print(inv[["id", "evento", "visto_por_el_modelo", "pct_agua", "pct_etiquetado"]].round(1).to_string(index=False))


def cmd_recorte(a):
    paq = cargar(a.modelo)
    inv = inventario().set_index("id")
    if a.id not in inv.index:
        raise SystemExit(f"{a.id} no está en el inventario. Usa: python src/probar_modelo.py listar")
    capas, y, v, pred = predecir(paq, a.id)
    m = ma.metricas(*confusion(y, v, pred))
    visto = "SÍ (entrenamiento)" if inv.loc[a.id, "visto_por_el_modelo"] else "NO (prueba)"
    print(f"Recorte {a.id} · modelo {a.modelo} · umbral {paq['umbral']:.3f} · ¿lo vio el modelo? {visto}")
    print(pd.Series(m)[COLS + ["TP", "FP", "FN", "TN"]].round(3).to_string())
    rgb = np.dstack([capas["red"], capas["green"], capas["blue"]])
    rgb = np.nan_to_num(np.clip(rgb / np.nanpercentile(rgb, 98), 0, 1))
    err = np.full(y.shape + (3,), 1.0)
    err[v & (y == 1) & pred] = (0.12, 0.37, 0.66)     # acierto agua: azul
    err[v & (y == 0) & pred] = (0.89, 0.34, 0.18)     # falsa alarma: rojo
    err[v & (y == 1) & ~pred] = (0.98, 0.75, 0.10)    # agua no vista: amarillo
    err[~v] = (0.7, 0.7, 0.7)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.5))
    ax[0].imshow(rgb); ax[0].set_title("Color real")
    ax[1].imshow(np.ma.masked_less(y, 0), cmap="Blues", vmin=0, vmax=1); ax[1].set_title("Etiqueta a mano")
    ax[2].imshow(np.ma.masked_where(~v, pred), cmap="Blues", vmin=0, vmax=1); ax[2].set_title(f"Predicción {a.modelo}")
    ax[3].imshow(err); ax[3].set_title("azul acierto · rojo falsa alarma · amarillo agua perdida")
    for x in ax:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{a.id} · IoU {m['IoU']:.2f} · visto: {visto}")
    PRUEBAS.mkdir(parents=True, exist_ok=True)
    ruta = PRUEBAS / f"{a.id}_{a.modelo}.png"
    fig.tight_layout(); fig.savefig(ruta, dpi=80); plt.close(fig)
    print(f"Imagen: {ruta}")


def cmd_visto(a):
    paq, inv = cargar(a.modelo), inventario()
    vistos = inv[inv["visto_por_el_modelo"]].groupby("evento").head(3)["id"]     # 3 por evento
    no_vistos = inv[~inv["visto_por_el_modelo"]]["id"]
    t = pd.DataFrame({f"visto ({len(vistos)} recortes de entrenamiento)": evaluar(paq, vistos),
                      f"no visto ({len(no_vistos)} recortes de Bolivia)": evaluar(paq, no_vistos)}).T
    print(f"Modelo {a.modelo} · umbral {paq['umbral']:.3f}")
    print(t[COLS].round(3).to_string())
    brecha = t["IoU"].iloc[0] - t["IoU"].iloc[1]
    if brecha > 0.1:
        lectura = "visto mucho mejor: posible sobreajuste"
    elif brecha < -0.1:
        lectura = ("no visto MEJOR que visto: no es sobreajuste; los recortes vistos son más difíciles "
                   "(poca agua, p. ej. Ghana 1 %). Compara la validación cruzada por evento para separar ambos efectos")
    else:
        lectura = "parecidos: no hay señal de sobreajuste"
    print(f"\nBrecha de IoU visto − no visto: {brecha:+.3f} → {lectura}")


def cmd_problemas(a):
    paq, inv = cargar(a.modelo), inventario()
    test = inv[inv["conjunto"] == "prueba"]["id"]
    base = evaluar(paq, test)
    print(f"Modelo {a.modelo} · referencia en Bolivia: IoU {base['IoU']:.3f}\n")

    print("1) SOBREAJUSTE — ¿rinde mucho mejor en lo que vio?")
    cmd_visto(a)

    print("\n2) RECORTES SIN AGUA — ¿inventa agua donde no hay?")
    secos = inv[(inv["px_agua"] == 0)]["id"]
    fp = sum(confusion(*predecir(paq, c)[1:])[1] for c in secos)
    px = inv.loc[inv["px_agua"] == 0, "px_etiquetados"].sum()
    print(f"   {len(secos)} recortes sin agua: marcó {fp:,} de {px:,} píxeles como agua ({100 * fp / px:.2f} %)")

    print("\n3) CAMBIO DE DOMINIO — ¿y si la imagen viene más brillante u oscura? (L1C vs L2A, otra cámara)")
    for f in (0.85, 1.15):
        m = evaluar(paq, test, transformar=lambda c, f=f: {b: x * f for b, x in c.items()})
        print(f"   bandas × {f}: IoU {m['IoU']:.3f} ({m['IoU'] - base['IoU']:+.3f})")
    m = evaluar(paq, test, transformar=lambda c: {b: x - 0.02 for b, x in c.items()})
    print(f"   bandas − 0,02 (corrección atmosférica aprox.): IoU {m['IoU']:.3f} ({m['IoU'] - base['IoU']:+.3f})")

    print("\n4) NEBLINA / NUBE DELGADA — mezcla con blanco")
    for alfa in (0.1, 0.25):
        m = evaluar(paq, test, transformar=lambda c, al=alfa: {b: (1 - al) * x + al * 0.3 for b, x in c.items()})
        print(f"   neblina {int(alfa * 100)} %: IoU {m['IoU']:.3f} ({m['IoU'] - base['IoU']:+.3f})")

    print("\n5) SENSIBILIDAD AL UMBRAL — ¿cambia mucho si el umbral se mueve un poco?")
    ancho = 0.1 * (ma.CATALOGO[paq["nombre"]]["rango"][1] - ma.CATALOGO[paq["nombre"]]["rango"][0])
    for d in (-ancho, ancho):
        m = evaluar(paq, test, umbral=paq["umbral"] + d)
        print(f"   umbral {paq['umbral'] + d:+.3f}: IoU {m['IoU']:.3f} ({m['IoU'] - base['IoU']:+.3f})")

    print("\n6) BORDES — ¿dónde se concentran los errores?")
    en_borde, total = 0, 0
    for c in test:
        _, y, v, pred = predecir(paq, c)
        agua = (y == 1)
        borde = binary_dilation(agua, iterations=2) & ~binary_erosion(agua, iterations=2)
        err = v & (pred != agua)
        en_borde += (err & borde).sum(); total += err.sum()
    print(f"   {100 * en_borde / max(total, 1):.0f} % de los errores está a ≤2 px (20 m) del borde del agua")

    muestras = pd.read_parquet(OUT / "muestras_entrenamiento.parquet")
    cols = [c for c in muestras.columns if c not in ("agua", "evento", "recorte")]
    from sklearn.ensemble import HistGradientBoostingClassifier
    print("\n7) FUGA ESPACIAL — división al azar por píxel vs. por evento (modelo hgb rápido)")
    rng = np.random.default_rng(0)
    al_azar = rng.random(len(muestras)) < 0.5
    hgb = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    hgb.fit(muestras.loc[al_azar, cols].to_numpy(), muestras.loc[al_azar, "agua"].to_numpy())
    p = hgb.predict(muestras.loc[~al_azar, cols].to_numpy()).astype(bool); yy = muestras.loc[~al_azar, "agua"].to_numpy() == 1
    iou_azar = (p & yy).sum() / (p | yy).sum()
    paq_h = {"nombre": "hgb", "estimador": hgb, "umbral": 0.5, "ventana": paq["ventana"]}
    iou_ev = evaluar(paq_h, test)["IoU"]
    print(f"   división al azar (píxeles de los mismos recortes): IoU {iou_azar:.3f}")
    print(f"   evento nuevo (Bolivia):                            IoU {iou_ev:.3f}")
    print(f"   inflado por fuga: {iou_azar - iou_ev:+.3f} → por eso se valida por evento")

    print("\n9) FUERA DE DISTRIBUCIÓN — ¿el agua de prueba se parece a la de entrenamiento?")
    fuera = {c: [] for c in cols}
    ref = muestras.loc[muestras["agua"] == 1, cols]
    lo, hi = ref.quantile(0.05), ref.quantile(0.95)
    for c_id in test:
        capas, y = ma.cargar_recorte(CFG, c_id)
        v = ma.mascara_valida(capas, y)
        if v.sum() < 100:
            continue
        F, nombres = ma.calcular_caracteristicas(capas, v, paq["ventana"])
        agua = pd.DataFrame(F[y[v] == 1], columns=nombres)
        for c in cols:
            fuera[c].append(((agua[c] < lo[c]) | (agua[c] > hi[c])).to_numpy())
    pct = pd.Series({c: 100 * np.concatenate(x).mean() for c, x in fuera.items()}).round(1)
    print("   % de píxeles de agua de prueba fuera del rango 5–95 % del entrenamiento:")
    print("   " + pct.to_string().replace("\n", "\n   "))
    print("   Los árboles (rf, hgb) no extrapolan: fuera de rango repiten la hoja más cercana.")

    print("\n8) ETIQUETAS BARAJADAS — control: si las etiquetas son azar, el modelo no debe aprender nada")
    y_bar = rng.permutation(muestras["agua"].to_numpy())
    hgb_b = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(muestras[cols].to_numpy(), y_bar)
    m = evaluar({"nombre": "hgb", "estimador": hgb_b, "umbral": 0.5, "ventana": paq["ventana"]}, test)
    print(f"   IoU con etiquetas barajadas: {m['IoU']:.3f}  (vs {base['IoU']:.3f} real). "
          f"Si fuera parecido, el modelo estaría aprendiendo ruido.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("listar")
    for n in ("recorte", "visto-vs-no-visto", "problemas"):
        p = sub.add_parser(n)
        p.add_argument("--modelo", default="hgb")
        if n == "recorte":
            p.add_argument("--id", required=True)
    a = ap.parse_args()
    {"listar": cmd_listar, "recorte": cmd_recorte, "visto-vs-no-visto": cmd_visto, "problemas": cmd_problemas}[a.cmd](a)


if __name__ == "__main__":
    main()
