---
language: es
license: cc-by-4.0
tags:
  - remote-sensing
  - sentinel-2
  - water-segmentation
  - flood-mapping
  - numpy
metrics:
  - iou
  - f1
---

# GHOST ATLAS · Detector de agua para Sentinel-2

Red neuronal pequeña (12 → 16 → 8 → 1, **353 parámetros**) que dice, píxel por píxel, si una imagen
Sentinel-2 muestra agua. Es parte de GHOST ATLAS, un prototipo de hackathon para analizar inundaciones
en Colombia. **No es un producto oficial y necesita revisión humana.**

## Resultado en un evento nunca visto (Bolivia, Sen1Floods11)

| Métrica | Valor | IC 95 % |
|---|---|---|
| IoU (Jaccard) | **0,829** | 0,70–0,89 |
| F1 (Dice) | 0,906 | 0,82–0,94 |
| Precisión (exactitud del usuario) | 0,911 | |
| Recall (exactitud del productor) | 0,901 | |
| Error de omisión / comisión | 9,9 % / 8,9 % | |
| AUC-ROC | 0,989 | |
| Área de agua real vs. predicha | 4.526 ha vs. 4.478 ha (−1,1 %) | |

- 15 recortes y 2,85 millones de píxeles etiquetados a mano.
- Los intervalos de confianza se obtienen con bootstrap por recorte.
- IoU por recorte: mediana 0,68, de 0,07 a 0,95. Falla en charcos pequeños dentro del bosque.

## Archivos

| Archivo | Contenido |
|---|---|
| `pesos.npz` | `W0 (12×16)`, `b0`, `W1 (16×8)`, `b1`, `W2 (8×1)`, `b2` + `media`, `desv` para estandarizar. Sin pickle |
| `config.json` | Arquitectura, las 12 variables en orden, umbral (0,895) y cómo se entrenó |
| `ghost_atlas_agua.py` | Código de inferencia; solo necesita `numpy` y `scipy` |
| `metricas_bolivia.json` | Todas las métricas de la evaluación |

## Uso

```python
from ghost_atlas_agua import ModeloAgua

modelo = ModeloAgua.cargar(".")
# bandas: dict con "blue", "green", "red", "nir", "swir16" -> matrices 2D de reflectancia 0–1
# (bandas Sentinel-2 B2, B3, B4, B8 y B11, todas a la misma resolución)
prob, agua = modelo.predecir(bandas)
explicacion = modelo.gradiente(modelo.calcular_variables(bandas, modelo.mascara_valida(bandas)))
```

## Cómo funciona

1. **Variables por píxel (12).** Cinco bandas; los índices NDWI, MNDWI y NDVI; y la media y desviación de
   NDWI y MNDWI en una ventana de 5×5 píxeles.
2. **Red.** Las variables se estandarizan con `media` y `desv`. Luego pasan por dos capas ReLU (16 y 8
   neuronas) y una salida sigmoide, que da la probabilidad de agua.
3. **Decisión.** Es agua si la probabilidad es ≥ 0,895. El umbral es alto porque se entrenó con clases
   balanceadas (42 % de agua frente a ~11 % en la realidad); equivale a una probabilidad real de ~0,6.

## Entrenamiento

- **Datos:** Sen1Floods11 v1.1, recortes Sentinel-2 etiquetados a mano.
- **Eventos de entrenamiento (9):** Ghana, India, Mekong, Nigeria, Pakistán, Paraguay, Somalia, España y EE. UU.
- **Muestreo:** hasta 1.500 píxeles de agua y 1.500 de no agua por recorte (450.822 en total).
- **Pérdida:** entropía cruzada binaria + L2 (λ = 10⁻⁴).
- **Optimizador:** Adam, η = 0,001, lotes de 1.024.
- **Parada temprana:** con la pérdida de Sri-Lanka (paciencia de 8 épocas); se guardó la época 14 de 22.
- **Umbral:** elegido en Sri-Lanka maximizando el IoU.
- **Bolivia no se usó para nada** hasta la evaluación final.
- **Backprop:** verificado contra derivadas numéricas, con un error relativo de ~10⁻¹⁰.

## Limitaciones

- **Cambio de dominio.** Se entrenó con Sentinel-2 **L1C** (techo de atmósfera). En imágenes **L2A**
  (superficie) el IoU puede caer: restar 0,02 a las bandas lo baja a ~0,56.
- **Nubes.** Una neblina del 25 % anula el modelo. Hay que enmascarar las nubes antes de usarlo.
- **No ve agua bajo vegetación o árboles**, ni la profundidad.
- **Ninguna prueba en Colombia todavía.** Hace falta etiquetar recortes colombianos antes de confiar en él
  allí.
- Validado en **un solo** evento no visto (Bolivia). El IC 95 % refleja la variación entre recortes, no
  entre eventos.

## Licencia y créditos

- **Datos de entrenamiento:** Sen1Floods11 (Bonafilia et al., 2020, Cloud to Street).
- **Imágenes:** Copernicus Sentinel-2 (ESA).
- **Licencia:** marcada como CC BY 4.0 para coincidir con la de los datos. **El equipo debe confirmarla
  antes de publicar.**
