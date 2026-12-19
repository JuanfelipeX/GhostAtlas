# Metodología de los modelos de agua (paso 3)

Código: [src/modelos_agua.py](../src/modelos_agua.py), con las funciones agrupadas por sección (A–H), y
[src/paso3_modelos_agua.py](../src/paso3_modelos_agua.py), que las ejecuta en orden (3.1–3.8).
Parámetros: sección `modelos` de [config/satelite.yaml](../config/satelite.yaml).

## 1. Qué problema de aprendizaje es

**Clasificación binaria supervisada por píxel.** Cada píxel es una fila; la etiqueta es *agua* (1) o
*no agua* (0). Las etiquetas las dibujaron personas sobre imágenes Sentinel-2 de 11 inundaciones reales
(Sen1Floods11, 2019).

| Tipo de modelo | ¿Usa las etiquetas para aprender? | Modelos |
|---|---|---|
| Regla física | No: el umbral se fija de antemano | `ndwi_0`, `mndwi_0` |
| Regla con umbral aprendido | Sí, 1 parámetro | `ndwi_umbral` |
| No supervisado | No: separa cada imagen en 2 grupos | `otsu_ndwi`, `kmeans` |
| Supervisado | Sí | `logistica`, `rf` (random forest), `hgb` (gradient boosting) |
| Ablación | Sí | `hgb_sin_contexto`: igual que `hgb` pero sin variables de vecindario |

Las etiquetas **siempre** se usan para evaluar, incluso en los modelos que no aprenden de ellas.

## 2. Carga de datos (sección A, celda 3.1)

- `listar_recortes` consulta el catálogo público de Sen1Floods11 (446 recortes etiquetados a mano).
- `elegir_recortes` toma hasta 20 por evento, al azar y con semilla fija, para que el entrenamiento quepa
  en un PC. El evento de prueba (Bolivia) se toma completo.
- `cargar_recorte` devuelve, para cada recorte de 512×512 px (10 m):
  - `capas`: reflectancia (0–1) de azul, verde, rojo, NIR y SWIR1. Son las 5 bandas que también tenemos
    de La Mojana.
  - `etiqueta`: `1` agua, `0` no agua, `-1` sin etiqueta (nube o fuera de lo que se revisó a mano).
- `mascara_valida` descarta los píxeles sin etiqueta o sin dato. Esos píxeles no cuentan ni para entrenar
  ni para evaluar.
- `inventario` produce `data/models/inventario_recortes.csv`: cuántos píxeles tiene etiquetados cada
  recorte y qué parte es agua.

**Distribución de las etiquetas:** cerca del 11 % de los píxeles etiquetados son agua, y 26 de los 213
recortes no tienen ni un píxel de agua. Las clases están **desbalanceadas**, lo que tiene dos
consecuencias:
1. La exactitud global engaña: decir "nunca hay agua" ya acierta un 89 %.
2. Hay que balancear el entrenamiento (sección 5) y medir con métricas centradas en el agua (sección 8).

## 3. División de los datos (sección B, celda 3.2)

**Se divide por evento, nunca por píxel ni al azar.** Píxeles vecinos son casi idénticos
(autocorrelación espacial). Si un mismo recorte aporta píxeles a entrenamiento y a prueba, el modelo se
evalúa sobre lo que ya vio, y la métrica sale inflada.

- **Prueba:** Bolivia completo. No se usa para entrenar, para elegir umbrales ni para elegir el modelo.
  Se mira una sola vez, al final (celda 3.7).
- **Validación cruzada, dejando un evento fuera** (*leave-one-event-out*): con 10 eventos de
  entrenamiento hay 10 rondas. En cada ronda se entrena con 9 eventos y se predice el décimo. Al final,
  cada recorte tiene una predicción hecha por un modelo que nunca lo vio (*predicción fuera de pliegue*).

Esta división mide lo que nos interesa: **¿funciona en una inundación nueva, en otro país, con otro
paisaje?** Es la misma pregunta que nos hacemos al aplicarlo a La Mojana.

## 4. Características (sección C, celda 3.3)

`calcular_caracteristicas` convierte la imagen en una tabla, con una fila por píxel válido:

| Grupo | Variables | Por qué |
|---|---|---|
| Bandas | azul, verde, rojo, NIR, SWIR1 | La señal cruda |
| Índices | NDWI, MNDWI, NDVI | Cocientes que resumen la física del agua (ver abajo) |
| Contexto | media y desviación de NDWI y MNDWI en ventana 5×5 | El píxel deja de verse aislado: el agua forma manchas continuas |

### ¿Qué es el NDWI y dónde se usa?

$$\text{NDWI} = \frac{\rho_{\text{verde}} - \rho_{\text{NIR}}}{\rho_{\text{verde}} + \rho_{\text{NIR}}} \in [-1, 1]$$

El agua refleja algo de verde y absorbe casi todo el infrarrojo cercano (NIR), así que su NDWI es
positivo. La vegetación refleja mucho NIR, así que su NDWI es negativo. El MNDWI cambia NIR por SWIR1 y
funciona mejor con agua turbia o cerca de ciudades.

**El NDWI no es una métrica de evaluación.** Es una transformación de los datos de entrada, y en este
proyecto cumple dos papeles:
1. **Característica (preprocesamiento):** entra como una columna más a la regresión logística, al random
   forest y al gradient boosting.
2. **Modelo de referencia:** la regla `NDWI > 0` es el modelo más simple posible. Cualquier modelo que
   aprenda tiene que superarla para justificar su complejidad.

El desempeño **siempre** se mide contra las etiquetas hechas a mano, con IoU, F2 y las demás métricas
(sección 8). La comparación con la clasificación SCL de la ESA en el paso 4 es solo una referencia
aproximada, porque el SCL también es un modelo y puede equivocarse.

## 5. Muestras de entrenamiento (sección D, celda 3.4)

`muestrear_pixeles` toma de cada recorte de entrenamiento hasta **1.500 píxeles de agua y 1.500 de no
agua**, al azar y con semilla fija. Así cada recorte pesa más o menos igual y las clases quedan
balanceadas. El muestreo balanceado cambia la proporción *a priori*, de ~11 % a ~50 % de agua: las
probabilidades que da el modelo salen infladas hacia "agua". Eso no se arregla con el entrenamiento sino
con el **umbral**, que se elige después (sección 7).

Las muestras se guardan en `data/models/muestras_entrenamiento.parquet` y se pueden abrir con pandas.

## 6. Los modelos y lo que optimizan (sección E)

| Modelo | Qué minimiza | ¿Mínimo global? | Frontera de decisión |
|---|---|---|---|
| `ndwi_0` | Nada | — | Recta NDWI = 0 |
| `otsu_ndwi` | Varianza dentro de cada clase del NDWI: $w_0\sigma_0^2 + w_1\sigma_1^2$ | Sí (prueba todos los cortes) | Un umbral distinto por imagen |
| `kmeans` | $J = \sum_i \lVert x_i - \mu_{c(i)} \rVert^2$ | No: algoritmo de Lloyd, mínimo local (se repite 5 veces) | Mediatriz entre 2 centros |
| `logistica` | Entropía cruzada + L2: $-\frac{1}{n}\sum [y\log p + (1-y)\log(1-p)] + \lambda\lVert w\rVert^2$ | Sí: es convexa | Hiperplano en el espacio de características |
| `rf` | Impureza de Gini, de forma voraz, árbol por árbol; promedia 100 árboles | No (voraz), pero el promedio reduce la varianza | No lineal, por tramos |
| `hgb` | Entropía cruzada, sumando árboles que siguen el gradiente (*boosting*) | No es convexo en los árboles; tiene parada temprana | No lineal, por tramos |

### ¿Un modelo lineal sirve si el mapa es "de todo menos lineal"?

Hay dos cosas distintas:
- **La forma del agua en el mapa** (ríos que serpentean, manchas irregulares) es muy no lineal. Pero
  ningún modelo de píxel la ve: cada píxel se clasifica casi por separado.
- **La frontera entre agua y no agua en el espacio espectral** sí es casi lineal. Por eso funciona
  `NDWI > 0`, que es una recta. Y la regresión logística, aunque es lineal en sus variables, recibe
  cocientes (NDWI, MNDWI): en las bandas originales su frontera ya es curva.

Por eso el script compara a propósito un modelo lineal (`logistica`) con dos no lineales (`rf`, `hgb`).
Si los no lineales no ganan con claridad, la complejidad extra no se justifica. Para que el modelo vea la
**forma** de la mancha, el siguiente paso son las variables de contexto (ya incluidas, y medidas con la
ablación `hgb_sin_contexto`). Después vendría una red convolucional (U-Net), que aprende sus propios
filtros espaciales. Necesita GPU y más tiempo del que tiene la hackathon.

### Por qué fallan Otsu y K-means

Los dos suponen que **cada imagen tiene dos grupos**. En un recorte sin agua (26 de 213) igual parten la
imagen en dos, por ejemplo potrero y bosque, y marcan uno de esos grupos como "agua". Se mantienen en la
comparación para mostrar ese límite.

## 7. Elección del umbral (sección F, celda 3.6)

Cada modelo da un **puntaje** por píxel: el NDWI o una probabilidad. "Agua" significa puntaje ≥ umbral.
En vez de dejar el umbral en 0,5, que con muestreo balanceado está sesgado, se elige así:

1. Durante la validación cruzada, `histograma` cuenta cuántos píxeles de agua y de no agua caen en cada
   intervalo de puntaje (200 intervalos).
2. `confusion_por_umbral` obtiene de ese histograma la matriz de confusión **para todos los umbrales a la
   vez**, sin volver a predecir.
3. `elegir_umbral` toma el umbral que maximiza el **IoU** sobre las predicciones fuera de pliegue.

El umbral se congela y se usa tal cual en la prueba de Bolivia.

## 8. Métricas (sección G, celdas 3.6 y 3.7)

Todas salen de la matriz de confusión, con el agua como clase positiva:

| Métrica | Fórmula | Lectura |
|---|---|---|
| **IoU** (principal) | TP / (TP + FP + FN) | Superposición entre la mancha predicha y la real. Ignora los TN, así que el 89 % de tierra no lo infla |
| **F2** | 5·TP / (5·TP + 4·FN + FP) | Le da más peso al recall: no ver agua que sí existe es peor que una falsa alarma |
| Precisión | TP / (TP + FP) | De lo que marqué como agua, cuánto lo era |
| Recall | TP / (TP + FN) | Del agua real, cuánta encontré |
| MCC, kappa | — | Acuerdo corregido por azar; sirven con clases desbalanceadas |
| Exactitud global | (TP + TN) / n | Se reporta, pero **engaña** con desbalance |
| Error de área | (predicho − real) / real | Lo que importa para decir "se inundaron X hectáreas" |

**Intervalos de confianza:** `bootstrap_por_recorte` remuestrea **recortes**, no píxeles, 1.000 veces. Los
píxeles de un recorte no son independientes: contar 262.000 píxeles como 262.000 observaciones daría
intervalos falsamente estrechos. Todos los modelos usan los mismos remuestreos (bootstrap pareado), así
que la columna `P(mejor_que_X)` dice con qué frecuencia un modelo le gana al elegido.

**Regla de elección:** se elige el modelo con mayor IoU en validación cruzada. Bolivia solo se reporta.
Si se eligiera mirando Bolivia, la prueba dejaría de ser independiente.

## 9. Limitaciones conocidas

- **Cambio de dominio:** Sen1Floods11 trae Sentinel-2 L1C (reflectancia en el techo de la atmósfera) y
  La Mojana es L2A (reflectancia en la superficie). Los índices (NDWI, MNDWI) son bastante robustos a esa
  diferencia; las bandas crudas, menos. Para eliminarla habría que descargar La Mojana en L1C, que Earth
  Search también ofrece.
- **Agua bajo vegetación:** ningún modelo óptico ve agua debajo de pasto o árboles. Para eso se usa radar
  (Sentinel-1), que Sen1Floods11 también trae.
- **20 recortes por evento:** es una submuestra para correr en un PC. Con
  `max_recortes_por_evento: null` se usan los 446.

## 10b. Red neuronal con backpropagation (paso 3b)

[src/paso3b_red_neuronal.py](../src/paso3b_red_neuronal.py) entrena `RedNeuronal` (sección I de
`modelos_agua.py`), escrita en NumPy para que cada operación esté a la vista.

- **Arquitectura:** 12 → 16 (ReLU) → 8 (ReLU) → 1 (sigmoide). Son 2 capas ocultas y 353 parámetros.
- **Pérdida:** entropía cruzada binaria + L2. **Optimizador:** Adam, en mini-lotes de 1.024 píxeles.
- **Validación:** Sri-Lanka, un evento completo. Se usa para dibujar la curva de pérdida y para la parada
  temprana; la prueba sigue siendo Bolivia.
- **Verificación del gradiente:** cada ∂L/∂W del backprop se compara con la derivada numérica
  [L(w+h) − L(w−h)] / 2h. El error relativo es de ~10⁻¹⁰, así que el backprop es correcto.

Backprop en una frase: el error de la salida, **p − y**, se propaga hacia atrás con la regla de la cadena.
Cada capa recibe δₖ = (δₖ₊₁ · Wₖ₊₁ᵀ) ⊙ ReLU′(zₖ), y el gradiente de sus pesos es aₖ₋₁ᵀ · δₖ.

## 11. Problemas posibles, probados en vivo

`python src/probar_modelo.py problemas --modelo red_neuronal`. Resultados con la red neuronal
(IoU de referencia en Bolivia: 0,829):

| # | Prueba | Resultado | Lectura |
|---|---|---|---|
| 1 | Visto vs. no visto | 0,64 vs. 0,83 | No es sobreajuste: los recortes vistos incluyen eventos con muy poca agua (Ghana 1 %), que bajan el IoU |
| 2 | Recortes sin agua | 0,04 % de falsas alarmas | No inventa agua (Otsu y K-means sí lo hacían) |
| 3 | Bandas ×0,85 / ×1,15 | −0,01 / +0,01 | Robusto a cambios de brillo proporcionales |
| 3 | Bandas −0,02 | **−0,27** | **Frágil a un desplazamiento fijo, como el que causa la corrección atmosférica (L1C → L2A). Es el riesgo principal al aplicarlo a La Mojana** |
| 4 | Neblina 10 % / 25 % | −0,05 / **−0,75** | Las nubes delgadas lo anulan: la máscara de nubes es indispensable |
| 5 | Umbral −0,1 / +0,1 | −0,02 / −0,26 | El umbral (0,895) está cerca del borde: subirlo hace perder agua rápido |
| 6 | Errores en el borde | 49 % a ≤ 20 m del borde | La mitad del error es de contorno, la otra mitad de contenido (agua turbia, sombras) |
| 7 | Fuga espacial | División al azar 0,89 vs. evento nuevo 0,74 | Dividir por píxel **infla el IoU en +0,15** |
| 8 | Etiquetas barajadas | IoU 0,00 | Control superado: el modelo aprende señal, no ruido |

### Resultado del paso 3: el ganador de la validación cruzada se cae en la prueba

| Modelo | IoU validación (10 eventos) | IoU prueba Bolivia |
|---|---|---|
| `rf` (elegido por la validación) | **0,86** (0,81–0,90) | **0,31** (0,21–0,45) |
| `hgb` | 0,85 | 0,81 |
| `logistica` | 0,79 | 0,80 |
| `ndwi_0` (regla, sin aprendizaje) | 0,69 | 0,83 |
| `red_neuronal` (paso 3b, validación solo en Sri-Lanka) | 0,83 | 0,83 |

Por qué (prueba 9, *fuera de distribución*): el agua de Bolivia es más oscura y limpia que la de
entrenamiento. Entre el 86 % y el 91 % de sus píxeles de agua tienen azul, verde y rojo fuera del rango
5–95 % visto al entrenar. Un random forest no extrapola: allí sus probabilidades bajan (mediana 0,66), y
el umbral de 0,83 aprendido en los otros eventos pierde dos tercios del agua. Con umbral 0,5 habría dado
0,71, pero cambiarlo después de mirar la prueba sería hacer trampa con ella.

Lecciones:
- La validación cruzada ya avisaba: la desviación entre eventos es de ±0,12, y los intervalos de
  `rf`, `hgb` y `hgb_sin_contexto` se superponen. Elegir "el máximo" entre modelos empatados es frágil.
  Para la próxima corrida, la regla debería ser **el modelo más simple dentro del intervalo del mejor**,
  o **el mejor peor evento**, decidida *antes* de mirar la prueba.
- Los modelos que leen sobre todo **índices** (regla NDWI, logística, red) aguantan el cambio de
  dominio; los que dependen de **bandas crudas** sufren. Coincide con la prueba 3 (desplazamiento −0,02).
- La Mojana es otro dominio más (L2A, Colombia). Antes de usar un modelo allí, hay que pasarlo por las
  pruebas 3 y 9.

**Qué hacer con el hallazgo 3:** para La Mojana, (a) descargar la escena en L1C, igual que el
entrenamiento; o (b) entrenar solo con índices (NDWI, MNDWI, NDVI y su contexto), que son cocientes y
resisten mejor un desplazamiento. Las dos opciones se pueden medir con esta misma prueba.

## 12. Siguiente pregunta: agrupar las zonas más afectadas

Esto ya no es clasificar píxeles. Es **agrupar** el resultado del mapa de agua nueva:

| Pregunta | Técnica | Por qué esa |
|---|---|---|
| ¿Qué manchas de inundación hay y qué tamaño tiene cada una? | Componentes conectados (`scipy.ndimage.label`) | Exacto, sin parámetros que adivinar; cada mancha queda con su área |
| ¿Dónde se concentran los píxeles inundados? | DBSCAN / HDBSCAN sobre coordenadas | Encuentra grupos de cualquier forma y marca el ruido; no exige decir cuántos grupos hay (K-means sí, y supone grupos redondos) |
| ¿Qué municipios forman un foco significativo, y no por azar? | I de Moran local (LISA) o Getis-Ord Gi* | Estadística espacial con prueba de significancia; da focos "alto-alto" |
| ¿Qué tipos de municipio afectado hay? | K-means o mezcla gaussiana (GMM) sobre variables estandarizadas: % área inundada, profundidad IDEAM, pendiente, daños UNGRD | Agrupa por perfil, no por ubicación |
| Regiones contiguas y homogéneas | SKATER / regionalización (`spopt`) | Agrupa por perfil con la condición de que los municipios sean vecinos |
