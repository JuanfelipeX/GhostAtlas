"""GHOST ATLAS — construye la base de datos normalizada y el dataset consolidado.

Uso (desde la raíz del repositorio):
    python src/paso1_base_datos.py                 # usa config/datos.yaml
    python src/paso1_base_datos.py --refrescar     # vuelve a descargar todo

Fuentes: IGAC (municipios, pendiente, La Niña), Excel 1990-2020, UNGRD 2021-2025, IDEAM.
Salida:  data/processed/ghost_atlas.gpkg  +  dataset_mpio_anio.csv / .parquet
"""
import argparse
import difflib
import json
import logging
import re
import sqlite3
import sys
import unicodedata
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("etl")
IMPACTOS = ["muertos", "heridos", "desaparecidos", "personas", "familias", "viv_destruidas",
            "viv_averiadas", "vias", "puentes_vehiculares", "puentes_peatonales", "acueductos",
            "alcantarillados", "centros_salud", "centros_educativos", "centros_comunitarios", "hectareas"]


# =========================================================================== utilidades
def norm(texto) -> str:
    """Mayúsculas, sin tildes ni signos: 'Bogotá, D.C.' -> 'BOGOTA D C'."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return ""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(c for c in t if not unicodedata.combining(c)).upper()
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", t)).strip()


def a_numero(serie: pd.Series, sin_cifra: set):
    """Convierte a número. Devuelve (valores, máscara de 'reportado sin cifra')."""
    texto = serie.astype(str).str.strip()
    flag = texto.map(norm).isin(sin_cifra)
    limpio = texto.str.replace(r"[$\s]", "", regex=True).str.replace(",", "", regex=False)
    return pd.to_numeric(limpio, errors="coerce"), flag


def http_json(url, params=None, metodo="get"):
    r = (requests.post if metodo == "post" else requests.get)(url, params=None if metodo == "post" else params,
                                                               data=params if metodo == "post" else None, timeout=180)
    r.raise_for_status()
    return r.json()


def arcgis_capa(url, cache: Path, simplificar=0.0, campos="*", geometria=True, refrescar=False):
    """Descarga completa de una capa ArcGIS REST (por lotes de objectIds) a GeoJSON en caché."""
    if cache.exists() and not refrescar:
        return gpd.read_file(cache) if geometria else pd.read_json(cache)
    ids = sorted(http_json(f"{url}/query", {"where": "1=1", "returnIdsOnly": "true", "f": "json"})["objectIds"])
    feats = []
    for i in range(0, len(ids), 500):
        params = {"objectIds": ",".join(map(str, ids[i:i + 500])), "outFields": campos,
                  "returnGeometry": str(geometria).lower(), "outSR": 4326, "f": "geojson" if geometria else "json"}
        if geometria and simplificar:
            params["maxAllowableOffset"] = simplificar
        data = http_json(f"{url}/query", params, metodo="post")
        feats += data["features"]
        log.info("   %s: %d/%d", url.rsplit("/services/", 1)[-1], len(feats), len(ids))
    cache.parent.mkdir(parents=True, exist_ok=True)
    if geometria:
        gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
        gdf.to_file(cache, driver="GeoJSON")
        return gdf
    df = pd.DataFrame([f["attributes"] for f in feats])
    df.to_json(cache, orient="records", force_ascii=False)
    return df


def socrata(dataset_id, cache: Path, refrescar=False):
    if cache.exists() and not refrescar:
        return pd.read_parquet(cache)
    filas, offset = [], 0
    while True:
        lote = http_json(f"https://www.datos.gov.co/resource/{dataset_id}.json",
                         {"$limit": 50000, "$offset": offset, "$order": ":id"})
        filas += lote
        offset += len(lote)
        if len(lote) < 50000:
            break
    df = pd.DataFrame(filas).astype(str)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


# =========================================================================== municipios
class Emparejador:
    """Asigna DIVIPOLA a un registro a partir del código y/o los nombres."""

    def __init__(self, mpios: pd.DataFrame, cfg):
        self.validos = set(mpios["divipola"])
        self.nombre_de = dict(zip(mpios["divipola"], mpios["municipio_norm"]))
        self.dpto_de_nombre = {norm(n): c for c, n in zip(mpios["dpto_cod"], mpios["departamento"])}
        self.dpto_de_nombre.update(cfg["alias_departamento"])
        self.por_dpto = {c: g.set_index("municipio_norm")["divipola"].to_dict() for c, g in mpios.groupby("dpto_cod")}
        self.umbral = cfg["similitud_minima_nombre"]

    def dpto(self, nombre):
        n = norm(nombre)
        if n in self.dpto_de_nombre:
            return self.dpto_de_nombre[n]
        m = difflib.get_close_matches(n, self.dpto_de_nombre, n=1, cutoff=self.umbral)
        return self.dpto_de_nombre[m[0]] if m else None

    def __call__(self, codigo, departamento, municipio):
        """Devuelve (divipola, método) o (None, 'sin_emparejar')."""
        mun = norm(str(municipio).split("/")[-1])          # Excel usa 'DEPTO/MUNICIPIO'
        cod = re.sub(r"\D", "", str(codigo or ""))
        cod = cod.zfill(5) if cod else ""
        if cod in self.validos and (not mun or difflib.SequenceMatcher(None, mun, self.nombre_de[cod]).ratio() >= 0.6):
            return cod, "codigo"
        d = self.dpto(departamento)
        if d and mun:
            tabla = self.por_dpto.get(d, {})
            if mun in tabla:
                return tabla[mun], "nombre"
            m = difflib.get_close_matches(mun, tabla, n=1, cutoff=self.umbral)
            if m:
                return tabla[m[0]], "nombre_aproximado"
        if cod in self.validos:                         # código válido pero nombre distinto: se confía en el código
            return cod, "codigo_nombre_distinto"
        return None, "sin_emparejar"


def cargar_municipios(cfg, cache, refrescar):
    c = cfg["municipios"]
    log.info("1/6 Municipios (IGAC)")
    gdf = arcgis_capa(c["url"], cache / "igac_municipios.geojson", c["simplificar_grados"], refrescar=refrescar)
    inv = {v: k for k, v in c["campos"].items()}
    gdf = gdf.rename(columns=inv)[list(c["campos"]) + ["geometry"]]
    gdf["divipola"] = gdf["divipola"].astype(str).str.zfill(5)
    gdf["dpto_cod"] = gdf["dpto_cod"].astype(str).str.zfill(2)
    gdf["municipio_norm"] = gdf["municipio"].map(norm)
    pend = arcgis_capa(c["pendiente_url"], cache / "igac_pendiente.json", geometria=False, refrescar=refrescar)
    pend = pend.rename(columns={v: k for k, v in c["pendiente_campos"].items()})[list(c["pendiente_campos"])]
    pend["divipola"] = pend["divipola"].astype(str).str.zfill(5)
    gdf = gdf.merge(pend.drop_duplicates("divipola"), on="divipola", how="left")
    gdf["geometry"] = gdf.geometry.make_valid()
    log.info("   %d municipios, %d con pendiente", len(gdf), gdf["pendiente_prom"].notna().sum())
    return gdf


# =========================================================================== eventos e impactos
def normalizar_eventos(df, fuente_id, cfg, emparejar, prefijo):
    """df ya tiene columnas canónicas. Devuelve (eventos, impactos, descartados)."""
    em = cfg["emparejamiento"]
    sin_cifra = set(norm(v) for v in em["valores_sin_cifra"])
    df = df.copy()
    df["tipo_evento"] = df["evento"].map(norm)
    df = df[df["tipo_evento"].isin(cfg["eventos_inundacion"])]
    df["fecha"] = pd.to_datetime(df["fecha"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    codigos = df["divipola"] if "divipola" in df else pd.Series("", index=df.index)
    res = [emparejar(c, d, m) for c, d, m in zip(codigos, df["departamento"], df["municipio"])]
    df["divipola"], df["metodo_emparejamiento"] = zip(*res) if res else ([], [])
    malos = df[df["divipola"].isna() | df["fecha"].isna()]
    df = df.drop(malos.index)

    imp = pd.DataFrame(index=df.index)
    flags = []
    for col in IMPACTOS:
        if col in df:
            imp[col], f = a_numero(df[col], sin_cifra)
        else:
            imp[col], f = np.nan, pd.Series(False, index=df.index)
        flags.append(f.rename(col))
    flags = pd.concat(flags, axis=1)
    imp["campos_sin_cifra"] = flags.apply(lambda r: ",".join(r.index[r]) or None, axis=1)

    df["evento_id"] = [f"{prefijo}-{i:06d}" for i in range(1, len(df) + 1)]
    imp.insert(0, "evento_id", df["evento_id"].values)
    precip = a_numero(df["precip_max_reportada"], sin_cifra)[0] if "precip_max_reportada" in df else np.nan
    eventos = pd.DataFrame({
        "evento_id": df["evento_id"], "fuente_id": fuente_id, "divipola": df["divipola"],
        "fecha": df["fecha"].dt.date.astype(str), "anio": df["fecha"].dt.year, "mes": df["fecha"].dt.month,
        "tipo_evento": df["tipo_evento"], "precip_max_reportada": precip,
        "departamento_original": df["departamento"], "municipio_original": df["municipio"],
        "metodo_emparejamiento": df["metodo_emparejamiento"],
        "otros": df.get("otros"), "fuente_original": df.get("fuente_original"),
    })
    return eventos.reset_index(drop=True), imp.reset_index(drop=True), malos


def cargar_excel(cfg, emparejar):
    c = cfg["excel"]
    log.info("2/6 Excel %s", c["ruta"])
    raw = pd.read_excel(ROOT / c["ruta"])
    df = raw.rename(columns={v: k for k, v in c["columnas"].items()})[list(c["columnas"])]
    df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d")
    anios = pd.to_datetime(df["fecha"]).dt.year
    df = df[anios.between(*c["anios"])]
    ev, imp, malos = normalizar_eventos(df, "EXCEL", cfg, emparejar, "EXC")
    log.info("   %d eventos (%d descartados)", len(ev), len(malos))
    return ev, imp, malos.assign(fuente_id="EXCEL")


def cargar_ungrd(cfg, emparejar, cache, refrescar):
    c = cfg["ungrd"]
    eventos, impactos, malos = [], [], []
    for ds in c["datasets"]:
        log.info("3/6 UNGRD %s", ds["id"])
        raw = socrata(ds["id"], cache / f"ungrd_{ds['id']}.parquet", refrescar)
        df = pd.DataFrame(index=raw.index)
        for canon, opciones in c["columnas"].items():
            col = next((o for o in opciones if o in raw.columns), None)
            if col is not None:
                df[canon] = raw[col]
        df["fecha"] = df["fecha"].str[:10]
        df = df[pd.to_datetime(df["fecha"], errors="coerce").dt.year.between(*ds["anios"])]
        fid = f"UNGRD_{ds['id']}"
        ev, imp, m = normalizar_eventos(df, fid, cfg, emparejar, f"UNG{ds['id'][:4].upper()}")
        log.info("   %d eventos de inundación (%d descartados)", len(ev), len(m))
        eventos.append(ev); impactos.append(imp); malos.append(m.assign(fuente_id=fid))
    return pd.concat(eventos), pd.concat(impactos), pd.concat(malos)


def deduplicar(eventos, impactos):
    """Quita registros idénticos (misma fuente, municipio, fecha y personas)."""
    clave = eventos[["fuente_id", "divipola", "fecha"]].assign(p=impactos["personas"].values)
    dup = clave.duplicated()
    log.info("   %d duplicados exactos eliminados", dup.sum())
    return eventos[~dup.values].reset_index(drop=True), impactos[~dup.values].reset_index(drop=True)


# =========================================================================== huellas geográficas
def cargar_igac_nina(cfg, mpios, cache, refrescar):
    c = cfg["igac_nina"]
    capas = []
    for lid, anio in c["capas"].items():
        log.info("4/6 IGAC La Niña capa %s (%s)", lid, anio)
        g = arcgis_capa(f"{c['url']}/{lid}", cache / f"igac_nina_{anio}.geojson", c["simplificar_grados"],
                        campos="EMERGENCIA", refrescar=refrescar)
        capas.append(g.assign(capa_anio=int(anio)))
    huellas = pd.concat(capas, ignore_index=True)
    huellas["geometry"] = huellas.geometry.make_valid()
    huellas = huellas[~huellas.geometry.is_empty].rename(columns={"EMERGENCIA": "emergencia"})
    huellas.insert(0, "huella_id", [f"IGAC-{a}-{i:05d}" for i, a in enumerate(huellas["capa_anio"], 1)])
    huellas["fuente_id"] = "IGAC_NINA"
    met = cfg["crs"]["metrico"]
    huellas["area_ha"] = huellas.to_crs(met).area / 1e4

    log.info("   cruzando %d polígonos con municipios", len(huellas))
    inter = gpd.overlay(huellas[["capa_anio", "geometry"]].to_crs(met),
                        mpios[["divipola", "geometry"]].to_crs(met), how="intersection", keep_geom_type=True)
    por_mpio = (inter.dissolve(by=["divipola", "capa_anio"]).area / 1e4).rename("area_inundada_ha").reset_index()
    area_mpio = mpios.set_index("divipola")["area_km2"] * 100
    # tope en 100 %: la simplificación de bordes puede dar valores apenas superiores
    por_mpio["pct_area_mpio"] = (100 * por_mpio["area_inundada_ha"] / por_mpio["divipola"].map(area_mpio)).clip(upper=100)
    return gpd.GeoDataFrame(huellas, geometry="geometry", crs="EPSG:4326"), por_mpio


def cargar_ideam(cfg, mpios, cache, refrescar):
    c = cfg["ideam"]
    log.info("5/6 IDEAM profundidad TR%s", c["periodo_retorno_anios"])
    ruta = cache / "ideam_profundidad_tr10.geojson"
    if refrescar or not ruta.exists():
        feats, offset, lote = [], 0, c.get("lote", 5000)
        while True:                                    # por lotes: el export completo se corta
            r = requests.get(c["url"], params={"$limit": lote, "$offset": offset, "$order": ":id"}, timeout=600)
            r.raise_for_status()
            nuevos = r.json()["features"]
            feats += nuevos
            offset += len(nuevos)
            log.info("   IDEAM: %d polígonos", len(feats))
            if len(nuevos) < lote:
                break
        ruta.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    g = gpd.read_file(ruta)
    g["geometry"] = g.geometry.make_valid()
    rangos = c["profundidades"]
    g["profundidad_rango"] = g["profundida"].str.strip()
    g["prof_min_m"] = g["profundidad_rango"].map(lambda r: rangos.get(r, [None] * 3)[0])
    g["prof_max_m"] = g["profundidad_rango"].map(lambda r: rangos.get(r, [None] * 3)[1])
    g["prof_repr_m"] = g["profundidad_rango"].map(lambda r: rangos.get(r, [None] * 3)[2])
    met = cfg["crs"]["metrico"]
    g["area_ha"] = g.to_crs(met).area / 1e4
    pts = g.copy()
    pts["geometry"] = g.to_crs(met).representative_point().to_crs("EPSG:4326")
    g["divipola"] = gpd.sjoin(pts[["geometry"]], mpios[["divipola", "geometry"]], how="left",
                              predicate="within")["divipola"].groupby(level=0).first()
    out = g.assign(fuente_id="IDEAM_TR10", periodo_retorno_anios=c["periodo_retorno_anios"],
                   centro_poblado=g["cenpob"], anio_elaboracion=pd.to_numeric(g["ano"], errors="coerce"))
    out.insert(0, "amenaza_id", [f"IDEAM-{i:06d}" for i in range(1, len(out) + 1)])
    out = out[["amenaza_id", "fuente_id", "divipola", "centro_poblado", "periodo_retorno_anios", "anio_elaboracion",
               "profundidad_rango", "prof_min_m", "prof_max_m", "prof_repr_m", "area_ha", "geometry"]]
    resumen = out.groupby("divipola").apply(lambda d: pd.Series({
        "ideam_ha_total": d["area_ha"].sum(),
        "ideam_ha_mayor_1_5m": d.loc[d["profundidad_rango"] == "> 1.5", "area_ha"].sum(),
        "ideam_prof_media_m": np.average(d["prof_repr_m"], weights=d["area_ha"]) if d["area_ha"].sum() else np.nan,
        "ideam_centros_poblados": d["centro_poblado"].nunique(),
    }), include_groups=False).reset_index()
    log.info("   %d polígonos, %d sin municipio", len(out), out["divipola"].isna().sum())
    return out, resumen


# =========================================================================== dataset consolidado
def dataset_mpio_anio(cfg, mpios, eventos, impactos, igac_mpio, ideam_mpio):
    p = cfg["periodo"]
    anios = range(p["anio_inicio"], p["anio_fin"] + 1)
    base = pd.MultiIndex.from_product([mpios["divipola"], anios], names=["divipola", "anio"]).to_frame(index=False)

    ev = eventos.merge(impactos, on="evento_id")
    agg = ev.groupby(["divipola", "anio"]).agg(
        n_eventos=("evento_id", "size"),
        **{f"{c}": (c, "sum") for c in IMPACTOS},
        precip_max_reportada=("precip_max_reportada", "max"),
        fuente=("fuente_id", lambda s: ",".join(sorted(set(s)))),
    ).reset_index()
    df = base.merge(agg, on=["divipola", "anio"], how="left")
    df["n_eventos"] = df["n_eventos"].fillna(0).astype(int)
    df[IMPACTOS] = df[IMPACTOS].fillna(0)
    df["hubo_inundacion"] = (df["n_eventos"] > 0).astype(int)

    # historial: solo años ANTERIORES (evita fuga de información hacia el objetivo)
    w = cfg["dataset"]["ventana_historial_anios"]
    df = df.sort_values(["divipola", "anio"])
    g = df.groupby("divipola")
    df[f"eventos_ult_{w}a"] = g["n_eventos"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum()).fillna(0)
    df[f"personas_ult_{w}a"] = g["personas"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum()).fillna(0)
    df["eventos_acumulados_previos"] = g["n_eventos"].transform(lambda s: s.shift(1).cumsum()).fillna(0)

    # huella observada IGAC: área del año de la capa, y huellas de años previos como antecedente
    piv = igac_mpio.pivot_table(index="divipola", columns="capa_anio", values="area_inundada_ha", aggfunc="sum")
    df["igac_area_inundada_ha_mismo_anio"] = [piv.at[d, a] if (d in piv.index and a in piv.columns) else np.nan
                                               for d, a in zip(df["divipola"], df["anio"])]
    def max_previa(d, a):
        vals = [piv.at[d, c] for c in piv.columns if c < a] if d in piv.index else []
        vals = [v for v in vals if pd.notna(v)]
        return max(vals) if vals else np.nan
    df["igac_max_area_inundada_previa_ha"] = [max_previa(d, a) for d, a in zip(df["divipola"], df["anio"])]
    df["igac_max_area_inundada_previa_ha"] = df["igac_max_area_inundada_previa_ha"].fillna(0)

    estaticas = mpios.drop(columns="geometry")[["divipola", "dpto_cod", "departamento", "municipio",
                                                "area_km2", "pendiente_prom"]]
    df = df.merge(estaticas, on="divipola", how="left").merge(ideam_mpio, on="divipola", how="left")
    df["tiene_estudio_ideam"] = df["ideam_ha_total"].notna().astype(int)
    df["fuente"] = df["fuente"].fillna("")
    df["periodo_fuente"] = np.where(df["anio"] <= cfg["excel"]["anios"][1], "EXCEL", "UNGRD")
    cols = ["divipola", "dpto_cod", "departamento", "municipio", "anio", "periodo_fuente"]
    return df[cols + [c for c in df.columns if c not in cols]]


# =========================================================================== escritura
def escribir(cfg, tablas_geo: dict, tablas: dict):
    gpkg = ROOT / cfg["salida"]["gpkg"]
    gpkg.parent.mkdir(parents=True, exist_ok=True)
    if gpkg.exists():
        gpkg.unlink()
    for nombre, gdf in tablas_geo.items():
        gdf.to_file(gpkg, layer=nombre, driver="GPKG")
    import pyogrio
    for nombre, df in tablas.items():
        df = df.reset_index(drop=True).copy()
        for c in df.columns:                      # columnas de texto con tipos mezclados -> texto
            if df[c].dtype == object:
                df[c] = df[c].where(df[c].isna(), df[c].astype(str))
        pyogrio.write_dataframe(df, gpkg, layer=nombre, driver="GPKG", append=False)
    with sqlite3.connect(gpkg) as con:
        idx = {"evento": ["divipola", "anio", "fuente_id"], "impacto": ["evento_id"],
               "dataset_mpio_anio": ["divipola", "anio"], "igac_nina_mpio": ["divipola"]}
        for t, cols in idx.items():
            for col in cols:
                con.execute(f'CREATE INDEX IF NOT EXISTS idx_{t}_{col} ON "{t}" ("{col}")')
    log.info("   %s", gpkg.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "datos.yaml"))
    ap.add_argument("--refrescar", action="store_true", help="ignora la caché y descarga de nuevo")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cache = ROOT / cfg["salida"]["cache"]
    out = ROOT / cfg["salida"]["carpeta"]

    mpios = cargar_municipios(cfg, cache, args.refrescar)
    emparejar = Emparejador(mpios, cfg["emparejamiento"])
    ev_x, imp_x, mal_x = cargar_excel(cfg, emparejar)
    ev_u, imp_u, mal_u = cargar_ungrd(cfg, emparejar, cache, args.refrescar)
    eventos, impactos = deduplicar(pd.concat([ev_x, ev_u], ignore_index=True),
                                   pd.concat([imp_x, imp_u], ignore_index=True))
    huellas, igac_mpio = cargar_igac_nina(cfg, mpios, cache, args.refrescar)
    ideam, ideam_mpio = cargar_ideam(cfg, mpios, cache, args.refrescar)

    log.info("6/6 Dataset consolidado y escritura")
    ds = dataset_mpio_anio(cfg, mpios, eventos, impactos, igac_mpio, ideam_mpio)
    hoy = date.today().isoformat()
    fuentes = pd.DataFrame(
        [{"fuente_id": "IGAC_MGN", "nombre": cfg["municipios"]["nombre"], "entidad": "IGAC", "url": cfg["municipios"]["url"]},
         {"fuente_id": "EXCEL", "nombre": cfg["excel"]["nombre"], "entidad": cfg["excel"]["entidad"], "url": cfg["excel"]["ruta"]}]
        + [{"fuente_id": f"UNGRD_{d['id']}", "nombre": d["nombre"], "entidad": "UNGRD",
            "url": f"https://www.datos.gov.co/d/{d['id']}"} for d in cfg["ungrd"]["datasets"]]
        + [{"fuente_id": "IGAC_NINA", "nombre": cfg["igac_nina"]["nombre"], "entidad": "IGAC", "url": cfg["igac_nina"]["url"]},
           {"fuente_id": "IDEAM_TR10", "nombre": cfg["ideam"]["nombre"], "entidad": "IDEAM", "url": cfg["ideam"]["url"]}]
    ).assign(fecha_descarga=hoy)
    deptos = mpios[["dpto_cod", "departamento"]].drop_duplicates().sort_values("dpto_cod")
    descartados = pd.concat([mal_x, mal_u], ignore_index=True).astype(str)

    escribir(cfg,
             {"municipio": mpios.drop(columns="municipio_norm"), "igac_nina_huella": huellas, "ideam_amenaza": ideam},
             {"fuente": fuentes, "departamento": deptos, "evento": eventos, "impacto": impactos,
              "igac_nina_mpio": igac_mpio, "ideam_amenaza_mpio": ideam_mpio, "dataset_mpio_anio": ds})
    ds.to_csv(out / "dataset_mpio_anio.csv", index=False, encoding="utf-8")
    ds.to_parquet(out / "dataset_mpio_anio.parquet", index=False)
    eventos.merge(impactos, on="evento_id").to_csv(out / "eventos_con_impacto.csv", index=False, encoding="utf-8")
    descartados.to_csv(out / "registros_no_emparejados.csv", index=False, encoding="utf-8")

    resumen = {
        "municipios": len(mpios), "eventos": len(eventos),
        "eventos_por_fuente": eventos["fuente_id"].value_counts().to_dict(),
        "metodo_emparejamiento": eventos["metodo_emparejamiento"].value_counts().to_dict(),
        "no_emparejados": len(descartados),
        "igac_poligonos_por_anio": huellas["capa_anio"].value_counts().sort_index().to_dict(),
        "ideam_poligonos": len(ideam), "dataset_filas": len(ds),
        "filas_con_inundacion": int(ds["hubo_inundacion"].sum()),
    }
    (out / "resumen_etl.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log.info(json.dumps(resumen, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
