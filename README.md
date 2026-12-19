# GHOST ATLAS

**¿Qué quedó bajo el agua?** Inundaciones en Colombia con datos abiertos (IGAC, IDEAM, UNGRD) e imágenes
satelitales Sentinel-2. Caso de estudio: **La Mojana**.

> Prototipo de hackathon. No reemplaza los productos oficiales. Las zonas con nubes se marcan como
> *sin información*, nunca como *seco*.

## Estructura

```
config/   parámetros (zona, fechas, fuentes, umbrales)
src/      los 4 pasos, en orden (+ modelos_agua.py: funciones del paso 3)
modelo_hf/ red neuronal lista para Hugging Face (pesos, config, inferencia, ficha)
docs/     diccionario de datos
data/     entradas y resultados
```

## Uso

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

| Paso | Comando | Qué hace | Resultado |
|---|---|---|---|
| 1 | `python src/paso1_base_datos.py` | Une 30 años de inundaciones (Excel + UNGRD) con IGAC e IDEAM por municipio | `data/processed/` |
| 2 | `python src/paso2_descargar_satelite.py` | Descarga Sentinel-2 de La Mojana antes y después | `data/satellite/*.tif` |
| 3 | `python src/paso3_modelos_agua.py` | Entrena y compara 9 modelos de agua con etiquetas reales (Sen1Floods11) | `data/models/` |
| 3b | `python src/paso3b_red_neuronal.py` | Red neuronal con backpropagation explícito | `data/models/` |
| 4 | `python src/paso4_mapa_agua.py --modelo hgb` | Mapa de agua nueva (inundación) antes vs. después | `data/satellite/antes_despues.png` |

Cada paso se configura en `config/` y guarda sus descargas en `data/raw/`, para no repetirlas.

## Datos

En el repositorio están los resultados livianos:
- `data/processed/dataset_mpio_anio.csv`: municipio × año, listo para modelar.
- `data/processed/eventos_con_impacto.csv`: cada inundación con sus daños.
- Los mapas y resúmenes en `data/satellite/` y `data/models/`.

Lo pesado (descargas crudas, GeoPackage, imágenes completas, modelos entrenados) se regenera con los pasos.
Columnas y advertencias: [docs/diccionario_datos.md](docs/diccionario_datos.md).
Cómo se entrenan y evalúan los modelos: [docs/metodologia_modelos.md](docs/metodologia_modelos.md).
Cómo leer cada gráfica, número y decisión: [docs/como_leer_resultados.md](docs/como_leer_resultados.md).
Resumen técnico en preguntas: [docs/panel_tecnico.md](docs/panel_tecnico.md).

| Fuente | Entidad |
|---|---|
| Límites y pendiente municipal | IGAC |
| Inundaciones 1990–2020 (Excel) | compilado por el equipo |
| Emergencias 2021–2025 | UNGRD (datos.gov.co) |
| Áreas inundadas La Niña 1988/2000/2011/2012 | IGAC (ICDE) |
| Profundidad de inundación TR10 | IDEAM (datos.gov.co) |
| Imágenes Sentinel-2 L2A | ESA / Copernicus vía Earth Search (AWS) |
| Etiquetas de agua hechas a mano | Sen1Floods11 (Cloud to Street) |

## Probar e interpretar los modelos

```powershell
python src/probar_modelo.py listar                          # qué recortes vio cada modelo
python src/probar_modelo.py recorte --modelo hgb --id Bolivia_103757
python src/probar_modelo.py visto-vs-no-visto --modelo hgb
python src/probar_modelo.py problemas --modelo hgb          # 9 pruebas de cosas que pueden fallar
python src/interpretar_modelos.py                           # qué variables usa cada modelo
```

## Evaluar solo en Bolivia y exportar el modelo

```powershell
python src/exportar_modelo.py     # pesos y config de la red -> modelo_hf/
python src/evaluar_bolivia.py     # métricas de agua en Bolivia (no visto) y qué aprendió
```
