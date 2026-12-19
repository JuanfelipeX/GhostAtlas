# GHOST ATLAS — Base de datos consolidada

Se construye con un solo comando, desde la raíz del repositorio:

```powershell
python src/paso1_base_datos.py
```

Todos los parámetros (fuentes, años, tipos de evento, tolerancias, CRS) están en
[`config/datos.yaml`](../config/datos.yaml). Las descargas se guardan en `data/raw/`; para bajarlas de nuevo
se usa `--refrescar`.

## Salidas (`data/processed/`)

| Archivo | Contenido |
|---|---|
| `ghost_atlas.gpkg` | Base normalizada. Se abre en QGIS, con GeoPandas (`gpd.read_file(..., layer=...)`) o como SQLite |
| `dataset_mpio_anio.csv` / `.parquet` | **Dataset consolidado para modelar**: una fila por municipio y año |
| `eventos_con_impacto.csv` | Cada inundación reportada con sus daños |
| `registros_no_emparejados.csv` | Registros que no se pudieron asignar a un municipio (para revisión manual) |
| `resumen_etl.json` | Conteos de la última ejecución |

## Modelo de datos

```
fuente ─┐
        ├─< evento >── impacto              (1 evento : 1 impacto)
departamento ─< municipio ─┤
                           ├─< igac_nina_huella      (polígonos observados)
                           ├── igac_nina_mpio        (área inundada por municipio y año de capa)
                           ├─< ideam_amenaza         (polígonos modelados TR10)
                           ├── ideam_amenaza_mpio    (resumen por municipio)
                           └── dataset_mpio_anio     (tabla final, municipio × año)
```

La llave común es **`divipola`**: el código DANE del municipio, con 5 dígitos (por ejemplo `05001` = Medellín).

### `municipio` (capa con geometría)
| Campo | Descripción |
|---|---|
| divipola | Código DANE, 5 dígitos (PK) |
| dpto_cod, departamento, municipio | Códigos y nombres oficiales (MGN 2021, IGAC) |
| area_km2 | Área oficial |
| pendiente_prom | Pendiente promedio del municipio (IGAC) |

### `evento`
| Campo | Descripción |
|---|---|
| evento_id | `EXC-…` (Excel) o `UNG…-…` (UNGRD) |
| fuente_id | FK a `fuente` |
| divipola, fecha, anio, mes | Dónde y cuándo |
| tipo_evento | Normalizado (`INUNDACION`, …) |
| precip_max_reportada | Solo para el Excel. **Unidad por confirmar** (el Excel dice "ml") |
| metodo_emparejamiento | `codigo`, `nombre`, `nombre_aproximado` o `codigo_nombre_distinto`: cómo se asignó el municipio |
| departamento_original, municipio_original, otros, fuente_original | Texto original, para trazabilidad |

### `impacto`
Una fila por evento: `muertos, heridos, desaparecidos, personas, familias, viv_destruidas, viv_averiadas, vias,
puentes_vehiculares, puentes_peatonales, acueductos, alcantarillados, centros_salud, centros_educativos,
centros_comunitarios, hectareas`.

`campos_sin_cifra` lista los campos donde la fuente dijo **"YES"**: hubo afectación, pero sin número. Esos
campos quedan vacíos (NULL), no en 0.

### `igac_nina_huella` (capa con geometría)
Polígonos de áreas inundadas interpretados de imágenes, escala 1:100.000, capas 1988, 2000, 2011 y 2012.
`capa_anio` se toma del nombre de la capa del IGAC.

### `igac_nina_mpio`
`divipola, capa_anio, area_inundada_ha, pct_area_mpio`: área inundada dentro de cada municipio. Los polígonos
superpuestos se unen antes de medir, para no contar dos veces la misma área.

### `ideam_amenaza` (capa con geometría) e `ideam_amenaza_mpio`
Profundidad **modelada** (no observada) para un periodo de retorno de 10 años en 35 centros poblados.
`prof_min_m / prof_max_m / prof_repr_m` salen de los rangos definidos en `config/datos.yaml`.

### `dataset_mpio_anio`: tabla final para modelar
| Grupo | Campos |
|---|---|
| Llave | `divipola, anio`, más nombres y `periodo_fuente` (EXCEL ≤ 2020, UNGRD ≥ 2021) |
| Objetivo posible | `hubo_inundacion` (0/1), `n_eventos`, `personas`, `viv_destruidas`, … |
| Historial (solo años **anteriores**) | `eventos_ult_5a`, `personas_ult_5a`, `eventos_acumulados_previos`, `igac_max_area_inundada_previa_ha` |
| Huella observada | `igac_area_inundada_ha_mismo_anio` (solo en 1988, 2000, 2011 y 2012) |
| Territorio | `area_km2`, `pendiente_prom`, `ideam_*`, `tiene_estudio_ideam` |
| Lluvia | `precip_max_reportada` (solo hay valor en años con evento del Excel) |

## Advertencias para modelar

1. **Fuga de información.** Las variables de historial usan solo años anteriores. No usen
   `igac_area_inundada_ha_mismo_anio` ni `personas` como variable de entrada si el objetivo es `hubo_inundacion`.
2. **Cambio de fuente en 2021.** El Excel (≤ 2020) y la UNGRD (≥ 2021) reportan de forma distinta. Usen
   `periodo_fuente` como variable, o validen por separado.
3. **Lluvia sesgada.** `precip_max_reportada` solo existe cuando hubo evento; no sirve para predecir si habrá evento.
4. **Validación espacial y temporal.** Separen train y test por años (por ejemplo, test = 2018–2020) o por
   departamentos, no por filas al azar.
5. **Sin cifra ≠ cero.** Revisen `impacto.campos_sin_cifra` antes de sumar daños.
