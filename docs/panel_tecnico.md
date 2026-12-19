# Panel técnico · Preguntas clave para revisar GHOST ATLAS con un científico de IA

Respuestas cortas, con el archivo y la función donde está cada cosa.

## 1. ¿Cuál es el objetivo?

Detectar **agua** píxel por píxel en imágenes Sentinel-2. Al comparar una imagen de antes y otra de
después de un evento, sale la **inundación nueva** en hectáreas. Es **segmentación binaria
supervisada**, con el píxel como unidad.

## 2. ¿Qué datos hay y para qué sirve cada uno?

| Dato | Uso | ¿Tiene etiquetas? |
|---|---|---|
| Sen1Floods11: 213 recortes de 512×512 px, 11 eventos, etiquetados a mano | Entrenar y evaluar | **Sí**: 1 agua, 0 no agua, −1 sin etiqueta |
| ↳ 9 eventos | Entrenamiento | |
| ↳ Sri-Lanka | Validación: parada temprana y umbral | |
| ↳ **Bolivia** (15 recortes) | **Prueba no vista** | |
| Sentinel-2 L2A de La Mojana, 2021 y 2022 | Aplicación (mapa de inundación) | **No** |
| Base municipal: Excel, UNGRD, IGAC, IDEAM | Contexto y un futuro modelo de riesgo | Reportes de eventos, no píxeles |

## 3. ¿Qué entidades actúan y en qué orden?

| # | Entidad | Qué hace | Dónde |
|---|---|---|---|
| 1 | Recorte | Lee 5 bandas (reflectancia 0–1) y la etiqueta | `modelos_agua.cargar_recorte` |
| 2 | Máscara válida | Descarta píxeles sin dato o sin etiqueta | `modelos_agua.mascara_valida` |
| 3 | Variables **x** (12) | 5 bandas + NDWI, MNDWI, NDVI + media y desviación 5×5 | `modelos_agua.calcular_caracteristicas` |
| 4 | Muestra | 1.500 px de agua + 1.500 de no agua por recorte | `modelos_agua.muestrear_pixeles` |
| 5 | Red **f(x; W)** | 12 → 16 (ReLU) → 8 (ReLU) → 1 (sigmoide) = **p** | `RedNeuronal._adelante` |
| 6 | Pérdida **L** | Entropía cruzada + L2 | `RedNeuronal._perdida` |
| 7 | Gradiente **∂L/∂W** | Backpropagation | `RedNeuronal._atras` |
| 8 | Optimizador | Adam: W ← W − η·m̂/(√v̂ + ε), con η = 0,001 | `RedNeuronal._adam` |
| 9 | Parada temprana | Se queda con la época de menor pérdida en Sri-Lanka | `RedNeuronal.fit` |
| 10 | Umbral **t** | Agua si p ≥ t; t = 0,895, el que maximiza el IoU en Sri-Lanka | `modelos_agua.elegir_umbral` |
| 11 | Métricas | IoU, F1, omisión, comisión… con IC por bootstrap | `src/evaluar_bolivia.py` |

## 4. ¿Qué es exactamente lo que se aprende?

353 números: W₀ (12×16), b₀, W₁ (16×8), b₁, W₂ (8×1) y b₂. Están guardados en
`modelo_hf/pesos.npz`. La estandarización (`media`, `desv`) **no se aprende**: se calcula de los datos de
entrenamiento.

## 5. ¿Qué se optimiza y qué se mide? (no es lo mismo)

- **Se optimiza** la entropía cruzada: es diferenciable y tiene la forma correcta para una probabilidad.
- **Se mide** el **IoU** = TP / (TP + FP + FN). No es diferenciable, pero es lo que importa en un mapa
  de agua, y la tierra bien clasificada (el 84 % de los píxeles) no lo infla.
- **El umbral une las dos cosas**: se elige maximizando el IoU sobre las probabilidades que da la red.

## 6. ¿Cómo funciona el backpropagation aquí?

Para un lote de píxeles:
1. **Adelante:** z₁ = xW₀ + b₀ → ReLU → z₂ → ReLU → z₃ → p = σ(z₃).
2. **Error en la salida:** ∂L/∂z₃ = **p − y**. Es la simplificación de usar sigmoide con entropía
   cruzada.
3. **Gradiente de cada capa:** ∂L/∂Wₖ = aₖ₋₁ᵀ · δₖ (la activación que entra, por el error de la capa).
4. **El error retrocede:** δₖ = (δₖ₊₁ · Wₖ₊₁ᵀ) ⊙ 1[zₖ > 0]. Las neuronas apagadas no reciben culpa.
5. **Verificación:** se compara con la derivada numérica [L(w+h) − L(w−h)] / 2h; el error relativo es
   ~10⁻¹⁰ (`src/paso3b_red_neuronal.py`, celda 3b.3).

Los mismos pasos, empezando en p en vez de en L, dan **∂p/∂x**: cuánto empuja cada variable hacia "agua".
Eso es la interpretabilidad (`ModeloAgua.gradiente`).

## 7. ¿Por qué η = 0,001, lotes de 1.024 y 16-8 neuronas?

- **η = 0,001** es el valor recomendado para Adam, y la curva de pérdida baja estable.
- **El lote de 1.024** hace unas 440 actualizaciones por época, que es rápido en CPU.
- **16-8 neuronas (353 parámetros)** frente a 450.000 ejemplos: ~1.300 ejemplos por parámetro, así que el
  riesgo de sobreajuste es bajo.
- **Nada de esto se ajustó con una búsqueda.** Son valores por defecto razonables. Una búsqueda de η y del
  tamaño de las capas queda pendiente.

## 8. ¿Cómo se evitó hacerse trampa?

- Se divide **por evento**, nunca por píxel. Dividir al azar inflaba el IoU en +0,15.
- El umbral y la parada temprana usan **Sri-Lanka**, no Bolivia.
- Bolivia se mira **una vez**. El umbral ideal a posteriori (0,94, IoU 0,832) se reporta, pero **no se
  usa**.
- Control con etiquetas barajadas: el IoU cae a 0. El modelo aprende señal, no ruido.

## 9. ¿Qué tan bueno es hoy? (Bolivia, nunca visto)

| Métrica | Valor |
|---|---|
| IoU | **0,829** (IC 95 %: 0,70–0,89) |
| F1 / Dice | 0,906 |
| Omisión (agua perdida) | 9,9 % |
| Comisión (falsa alarma) | 8,9 % |
| AUC-ROC | 0,989 |
| Error de área | −1,1 % (4.526 ha reales frente a 4.478 ha predichas) |

**Referencia:** la regla `NDWI > 0`, sin aprendizaje, da 0,832 en Bolivia. **La red no le gana a la regla
física en este evento.** Su ventaja está en la validación cruzada: 0,83 frente a 0,69.

Se corre con `python src/evaluar_bolivia.py`.

## 10. ¿Qué aprendió?

- **Índices sobre colores:** desordenar los índices hace caer el IoU 0,73; las bandas crudas, 0,34; el
  contexto, 0,06.
- **Dirección (∂p/∂x)** cerca del umbral: MNDWI +0,35, rojo +0,31 (agua turbia) y NDWI +0,16 empujan a
  "agua"; NDVI −0,54 (vegetación) empuja a "tierra". Tiene sentido físico.
- **Separación:** la mediana de p es 0,996 en agua y 0,008 en tierra. El modelo está seguro casi
  siempre; los errores se concentran en los bordes y en el agua chica o bajo vegetación.

## 11. ¿Dónde puede fallar?

| Riesgo | Evidencia |
|---|---|
| L1C → L2A (La Mojana) | Bandas −0,02 → IoU 0,56 |
| Neblina | 25 % → IoU 0,08 |
| Agua pequeña bajo el bosque | Peor recorte de Bolivia: IoU 0,07 |
| Validado en 1 solo evento | El IC no cubre la variación entre eventos |

## 12. ¿Cómo se publica?

La carpeta `modelo_hf/` ya está lista: pesos `.npz` sin pickle, `config.json`, código de inferencia y una
ficha del modelo (`README.md`). Para subirla:

```powershell
pip install huggingface_hub
hf auth login
hf upload <usuario>/ghost-atlas-agua modelo_hf .
```

En versiones viejas de `huggingface_hub` el comando es `huggingface-cli`. Antes de subir: confirmar la
licencia y regenerar los archivos con:

```powershell
python src/exportar_modelo.py
python src/evaluar_bolivia.py
```
