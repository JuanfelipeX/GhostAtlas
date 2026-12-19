# GHOST ATLAS — ¿Qué quedó bajo el agua?

Análisis de inundaciones en Colombia que une **30 años de reportes de daños**, **huellas oficiales de
inundación (IGAC)** e **imágenes satelitales Sentinel-2 antes/después**. Caso de estudio: **La Mojana**.

> Prototipo de hackathon. No reemplaza los productos oficiales del IGAC, IDEAM o UNGRD.
> Las zonas cubiertas por nubes se marcan como *sin información*, nunca como *seco*.

## Instalación

```powershell
git clone <url-del-repo>
cd GhostAtlas
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Flujo de trabajo

| Paso | Comando | Resultado | Tiempo |
|---|---|---|---|
| 1. Base de datos consolidada | `python etl/build_database.py` | `data/processed/` (dataset municipio × año, eventos, GeoPackage) | ~20 min la 1.ª vez, ~5 min después |
| 2. Imágenes satelitales | `python flood/s2_download.py` | `data/satellite/la_mojana_<fecha>.tif` (~60 MB c/u) | ~10 min |
| 3. Mapa de agua antes/después | `python flood/water_change.py` | `cambio_agua.tif`, `antes_despues.png`, `resumen_agua.json` | <1 min |

Los archivos pesados (descargas crudas, GeoPackage, imágenes satelitales) **no están en el repositorio**:
cada quien los regenera con los comandos de arriba. Lo que sí está versionado:

- `data/processed/dataset_mpio_anio.csv` / `.parquet` — **dataset listo para modelar**
- `data/processed/eventos_con_impacto.csv`, `resumen_etl.json`, `registros_no_emparejados.csv`
- `data/satellite/cambio_agua.tif`, `antes_despues.png`, `resumen_agua.json`
- `data/raw/datos_precipitaciones_inundaciones_1990_2020_colombia.xlsx` (fuente que no se puede descargar)

## Estructura

```
etl/            base de datos consolidada (config.yaml, build_database.py, DICCIONARIO_DATOS.md)
flood/          análisis satelital (config.yaml, s2_download.py, water_change.py)
data/           datos (ver arriba qué se versiona)
app.py, *_engine.py, contracts.py, smoke_test.py   prototipo anterior: detección de personas con YOLO
```

## Fuentes

| Fuente | Entidad | Uso |
|---|---|---|
| Límites y pendiente municipal | IGAC | llave geográfica (DIVIPOLA) |
| Inundaciones 1990–2020 (Excel) | compilado por el equipo | eventos y daños |
| Emergencias 2021–2025 | UNGRD (datos.gov.co) | eventos y daños |
| Áreas inundadas La Niña 1988/2000/2011/2012 | IGAC (ICDE) | huella observada |
| Profundidad de inundación TR10 | IDEAM (datos.gov.co) | amenaza modelada |
| Sentinel-2 L2A | ESA / Copernicus vía Earth Search (AWS) | agua antes/después |

Detalle de tablas y columnas: [etl/DICCIONARIO_DATOS.md](etl/DICCIONARIO_DATOS.md).

## Estado

- [x] Base de datos consolidada (15.429 eventos, 1.121 municipios, 1990–2025)
- [x] Mapa de agua antes/después en La Mojana (NDWI + máscara de nubes)
- [ ] Ampliar la zona hacia el suroccidente (la inundación sale del recorte actual)
- [ ] Comparar modelos de agua: NDWI vs Otsu vs regresión logística + métricas (IoU, F2, error de área)
- [ ] Cruce con huella IGAC 2011, municipios y vías
- [ ] Modelo de riesgo municipal con `dataset_mpio_anio`
- [ ] App Streamlit con vista 3D
