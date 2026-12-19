# Cómo leer los resultados de GHOST ATLAS

Guía para entender cada gráfica, de dónde sale cada número, qué aprendió cada modelo y por qué se tomó
cada decisión. Los números vienen de `data/models/` y se regeneran con:

```powershell
python src/paso3_modelos_agua.py      # 9 modelos, validación y prueba
python src/paso3b_red_neuronal.py     # red neuronal con backprop
python src/interpretar_modelos.py     # interpretabilidad (esta guía)
```

---

## 0. Antes de empezar: qué datos usa este modelo (y cuáles no)

El modelo de agua (paso 3) **solo mira píxeles de una imagen satelital**: cinco colores (azul, verde, rojo,
infrarrojo cercano y SWIR) y tres índices calculados con ellos. **No usa** la base de datos del paso 1, ni
la profundidad del IDEAM, ni la ubicación, ni lo que pasó en el municipio vecino.

Son dos preguntas distintas, y por eso son dos modelos distintos:

| | Modelo de agua (hecho) | Modelo de riesgo municipal (por hacer) |
|---|---|---|
| Pregunta | ¿Este píxel está bajo el agua **en esta foto**? | ¿Qué probabilidad tiene **este municipio** de inundarse **este año**? |
| Unidad | Píxel de 10 m | Municipio × año |
| Datos | Sentinel-2 | `dataset_mpio_anio`: historial, huella IGAC, profundidad IDEAM, pendiente, vecinos |
| Etiqueta | Dibujada a mano sobre la imagen | ¿Hubo reporte de inundación ese año? (Excel + UNGRD) |
| "Si el vecino se inundó…" | No aplica | Sí: es una variable de **rezago espacial** (ver sección 8) |

---

## 1. La métrica: IoU del agua

**IoU** (*Intersection over Union*, intersección sobre unión) mide cuánto se superponen la mancha de agua
que predijo el modelo y la mancha real dibujada a mano.

$$\text{IoU} = \frac{\text{agua en ambas}}{\text{agua en cualquiera de las dos}} = \frac{TP}{TP + FP + FN}$$

- **TP** (verdadero positivo): agua real que el modelo marcó como agua.
- **FP** (falso positivo): tierra que el modelo marcó como agua, es decir, una falsa alarma.
- **FN** (falso negativo): agua real que el modelo no vio, o sea, agua perdida.
- **TN** (tierra bien clasificada) **no entra en la fórmula**. Eso es a propósito: el 84–89 % de los
  píxeles es tierra, y si contara, cualquier modelo parecería bueno.

**Cuenta real en Bolivia** (`python src/interpretar_modelos.py`, sección I.1):

| Modelo | TP | FP | FN | IoU |
|---|---|---|---|---|
| `ndwi_0` | 402.455 | 30.944 | 50.188 | 402.455 / 483.587 = **0,832** |
| `rf` | 145.917 | 16.723 | 306.726 | 145.917 / 469.366 = **0,311** |

El `rf` tiene pocas falsas alarmas (16.723), pero **pierde 306.726 píxeles de agua**. Para un
rescatista, ese es el peor error posible.

**Cómo leerlo:** IoU = 1 es perfecto; 0,8 ya es muy bueno para agua satelital; menos de 0,5 no sirve.
IoU = 0,83 no significa "acierta el 83 % de los píxeles". Significa que, de toda la zona que alguien
llamó agua (el modelo o la persona), el 83 % la llamaron agua los dos.

---

## 2. Gráfica `comparacion_modelos.png`

Cada modelo tiene **dos barras**:
- **Celeste:** validación cruzada. Es el IoU con 10 eventos, donde cada evento se predice con un modelo
  que no lo vio.
- **Azul oscuro:** prueba en Bolivia. Es el IoU en un evento que ningún modelo vio jamás.
- **La línea negra** es el intervalo de confianza del 95 %. Se obtiene remuestreando recortes 1.000
  veces (*bootstrap*). Si las líneas de dos modelos se cruzan, no se puede decir con seguridad cuál es mejor.

**Qué dice:**
1. Los supervisados (`rf`, `hgb`, `logistica`) ganan en validación (0,79–0,86) frente a la regla NDWI
   (0,69).
2. En Bolivia, **`rf` se desploma** (0,86 → 0,31). La regla más simple, `ndwi_0`, logra 0,83.
3. `otsu_ndwi` y `kmeans` son los peores, porque inventan agua en recortes que no la tienen.
4. Las líneas de `rf`, `hgb` y `hgb_sin_contexto` se cruzan en validación, así que en realidad estaban
   empatados. Elegir el máximo entre modelos empatados fue frágil.

---

## 3. Gráfica `curva_aprendizaje_red.png`

- **Eje x:** la época, es decir, una pasada completa por los 450.822 píxeles de entrenamiento en lotes
  de 1.024. Son unas 440 actualizaciones de pesos por época.
- **Eje y:** la entropía cruzada, que es la pérdida que el backprop minimiza. Más baja es mejor.
- **Línea azul:** la pérdida en los 9 eventos de entrenamiento. Baja de 0,185 a 0,143.
- **Línea naranja:** la pérdida en Sri-Lanka, que la red no usa para aprender. Baja de 0,223 a 0,193.
- **Línea punteada:** la época 14, la de menor pérdida en validación. Esos son los pesos que se guardaron.

**Cómo se interpreta:**
- Las dos curvas bajan juntas al inicio: la red aprende algo que sirve también en un evento nuevo.
- Después de la época 14, la de entrenamiento sigue bajando y la de validación se estanca. Ese es el
  punto donde empezaría a memorizar. La **parada temprana** esperó 8 épocas sin mejora (`paciencia: 8`)
  y se detuvo en la 22.
- La distancia entre las curvas (~0,05) no crece. No es un sobreajuste que empeora: Sri-Lanka
  simplemente es más difícil.

---

## 4. Gráfica `ejemplo_caracteristicas.png`

Es un recorte de Paraguay. Cada panel es **una de las columnas** que recibe el modelo:

| Panel | Qué es | Escala de color |
|---|---|---|
| Color real | Rojo, verde y azul, con la neblina atmosférica restada | El río café es agua con mucho sedimento |
| Etiqueta | Lo que dibujó una persona | Azul = agua · beige = no agua · gris = sin etiqueta (no cuenta) |
| NDWI | (verde − NIR) / (verde + NIR) | De −0,6 (rojo) a +0,6 (azul). Blanco ≈ 0, el umbral de la regla |
| MNDWI | (verde − SWIR) / (verde + SWIR) | Igual. Marca el río y las lagunas con más fuerza que el NDWI |
| NDWI promedio 5×5 | Media del NDWI en un cuadrado de 50 m × 50 m | Igual, pero suavizado: quita el ruido de píxeles sueltos |
| Desviación NDWI 5×5 | Cuánto varía el NDWI en ese cuadrado | De 0 (negro, zona pareja) a 0,3 (amarillo). **Brilla en los bordes del agua** |

Todas las escalas van de −0,6 a 0,6 (o de 0 a 0,3) para que sean comparables. Lo que importa es el
signo: **azul es agua y rojo es tierra**. Nótese que el río tiene NDWI cercano a 0,1 (azul pálido) por el
sedimento, mientras que el MNDWI lo marca con claridad (0,5): por eso los modelos se apoyan más en el
MNDWI.

---

## 5. Gráfica `interpretabilidad.png`: ¿qué aprendió cada modelo?

Todo se mide en Bolivia, el evento que ningún modelo vio.

### Panel 1 · Importancia por permutación

Para cada variable: se **desordena** esa columna (se barajan sus valores entre píxeles), se vuelve a
predecir y se mide **cuánto cae el IoU**. Si el modelo no usa la variable, el IoU no cambia.

**Por grupo** (se desordena todo el grupo junto; es más confiable porque NDWI, MNDWI y verde están muy
relacionados):

| Grupo | Red neuronal | `hgb` | `rf` | Logística |
|---|---|---|---|---|
| Índices (NDWI, MNDWI, NDVI) | **0,73** | **0,72** | 0,26 | **0,74** |
| Bandas crudas (5 colores) | **0,34** | 0,00 | 0,10 | 0,07 |
| Contexto 5×5 | 0,06 | 0,03 | 0,17 | 0,11 |

Conclusiones:
- **Todos los modelos que funcionan se apoyan sobre todo en los índices.** El agua se reconoce por cómo
  absorbe el infrarrojo, no por su color.
- **`hgb` casi no usa las bandas crudas**. Por eso resiste bien el cambio de dominio. **La red neuronal
  sí las usa** (0,34; el NIR solo aporta 0,34). Eso explica por qué se cae cuando se resta 0,02 a las
  bandas (prueba 3 de `probar_modelo.py`).
- **El hallazgo clave del `rf`:** desordenar la banda verde **mejora** su IoU en 0,31 (la barra roja
  negativa). El `rf` aprendió una regla sobre el verde que en Bolivia es falsa. El agua de Bolivia tiene
  verde entre 0,05 y 0,085, mientras que el agua de entrenamiento estaba entre 0,074 y 0,198: está **fuera
  de lo que vio**. Esa sola variable explica su caída.

### Panel 2 · Dirección del gradiente de la red (∂p/∂x)

Es **el mismo backpropagation** del entrenamiento, pero llevado hasta la entrada, x, en vez de quedarse
en los pesos, W. Responde a la pregunta: *si esta variable sube una desviación estándar, ¿cuánto cambia
la probabilidad de agua?* Se mide en los 14.410 píxeles donde la red duda (0,3 < p < 0,97), porque allí
es donde se toma la decisión.

| Empuja hacia **agua** (azul) | Empuja hacia **no agua** (rojo) |
|---|---|
| MNDWI +0,35 (en el 99,8 % de los píxeles) | NDVI −0,54: la vegetación verde no es agua |
| rojo +0,31 (agua turbia, con sedimento) | NDWI promedio 5×5 −0,28 (*) |
| NDWI +0,16 | verde −0,27, azul −0,17 |

Tiene sentido físico: el agua tiene MNDWI y NDWI altos y NDVI bajo, y el agua de inundación es turbia
(refleja algo de rojo).

(*) **Advertencia de interpretación:** un gradiente mueve **una** variable y deja las demás quietas.
Como NDWI y NDWI promedio casi siempre suben juntos, sus gradientes se compensan (+0,16 y −0,28). No
hay que leer cada signo por separado, sino el grupo. La permutación por grupos es la medida más
robusta.

**Por qué el gradiente es casi 0 en "agua segura" y en "tierra segura":** la sigmoide se aplana cerca de
0 y de 1 (su derivada es p·(1−p), que vale 0,0 si p ≈ 1). Cuando el modelo ya está seguro, mover un poco
una variable no cambia nada.

### Paneles 3 y 4 · Dependencia parcial

Se toman 3.000 píxeles de Bolivia, se fija **una** variable en un valor (por ejemplo, NDWI = 0,2) para
todos, y se promedia la probabilidad de agua. Repetido para cada valor, eso da una curva.

- **Franja gris:** valores del agua de entrenamiento (5–95 %). **Franja amarilla:** valores del agua de
  Bolivia.
- **Logística (morado):** una curva en S limpia. Sube de 0 a 1 entre NDWI −0,4 y 0,2. Es la forma de un
  modelo lineal en los índices.
- **Red neuronal (azul):** sube suave y **sigue subiendo** más allá de lo que vio. Extrapola.
- **`rf` y `hgb` (rojo, verde):** escalones que **se aplanan** fuera de la franja gris. Un árbol no puede
  inventar valores nuevos: fuera de lo visto repite la última hoja. En el panel 4 se ve que, en el verde
  bajo de Bolivia (franja amarilla), el `rf` queda plano en la probabilidad baja.

Las curvas promedio quedan bajas (0,2–0,4) porque la mayoría de los píxeles son tierra y el resto de sus
variables sigue diciendo "tierra". Lo que importa es la **forma**.

### Logística · razón de momios (sección I.6)

`exp(coeficiente)`: cuánto se multiplican los momios de "agua" por cada desviación estándar que sube la
variable. NDWI ×368 y SWIR ×0,02: la logística reconstruyó por su cuenta algo parecido al MNDWI
(verde alto y SWIR bajo). Con variables tan correlacionadas, los coeficientes individuales se inflan y
se compensan; por eso se reportan también los grupos.

---

## 6. El backpropagation, la tasa de aprendizaje y Adam

### La actualización

$$W \leftarrow W - \eta \cdot \frac{\partial L}{\partial W}$$

- **W:** los pesos (353 números en la red 12 → 16 → 8 → 1).
- **L:** la pérdida, entropía cruzada + L2:
  $L = -\tfrac{1}{n}\sum [y\log p + (1-y)\log(1-p)] + \tfrac{\lambda}{2}\sum W^2$, con λ = 0,0001.
- **∂L/∂W:** el gradiente. Indica hacia dónde sube la pérdida; por eso se resta, para bajar.
- **η** (la letra que en la fórmula se ve como "mu"): la **tasa de aprendizaje**, o *learning rate*.
  Elegimos **η = 0,001**.

### Por qué η = 0,001

Es el valor por defecto que recomiendan los autores de Adam (Kingma y Ba, 2015), y funciona para redes
pequeñas con entradas estandarizadas. **No lo ajustamos.** Es una decisión razonable, no optimizada.

- Si η es muy grande (0,1), los pasos saltan por encima del mínimo y la pérdida oscila o explota.
- Si es muy pequeño (0,00001), aprende tan lento que la parada temprana corta antes de llegar.
- La curva de aprendizaje baja de forma estable desde la época 1: η no es ni muy grande ni muy pequeño.

Para justificarlo con datos, se puede probar 0,0003, 0,001 y 0,003 y comparar la pérdida de validación.
Esa búsqueda de hiperparámetros queda pendiente.

### Adam: la fórmula real

No usamos la actualización simple de arriba (SGD) sino **Adam**, que a cada peso le da su propio paso:

$$m \leftarrow 0{,}9\,m + 0{,}1\,g \qquad v \leftarrow 0{,}999\,v + 0{,}001\,g^2 \qquad W \leftarrow W - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

- **m:** promedio de los gradientes recientes (*momento*). Mantiene la dirección y suaviza el ruido de
  cada lote.
- **v:** promedio de los gradientes al cuadrado. Mide qué tan grande y ruidoso es el gradiente de cada
  peso.
- **m̂/√v̂** vale como mucho alrededor de ±1. Por eso **cada peso se mueve como máximo ~η = 0,001 por
  paso**, sin importar la escala de su gradiente. Las variables con gradientes chicos no se quedan
  atrás.

Tamaños medidos con los pesos finales (sección I.4): |∂L/∂W| es de 0,03 a 0,09 por capa y |W| de 0,3 a
1,0. Con SGD, el paso sería de 0,00004 a 0,00009; con Adam es ~0,001.

### Cómo viaja el error (backprop), en este modelo

1. **Adelante:** x (12 variables) → z₁ = xW₁ + b₁ → ReLU → z₂ → ReLU → z₃ → sigmoide → p.
2. **Error en la salida:** δ₃ = p − y. Si la red dijo 0,2 en un píxel de agua, δ₃ = −0,8.
3. **Gradiente de la última capa:** ∂L/∂W₃ = a₂ᵀ·δ₃. Cada peso cambia en proporción a cuánto se activó
   su neurona de entrada.
4. **Hacia atrás:** δ₂ = (δ₃·W₃ᵀ) ⊙ ReLU′(z₂). Las neuronas apagadas (z ≤ 0) no reciben culpa.
5. Se repite hasta W₁. **Verificado:** coincide con la derivada numérica, con un error de ~10⁻¹⁰.

### Qué podría generalizar mal (y lo que medimos)

| Riesgo | Evidencia | Estado |
|---|---|---|
| Memorizar los 9 eventos | Las curvas de entrenamiento y validación no se separan cada vez más | Controlado con parada temprana |
| Depender de bandas crudas | Bandas crudas: 0,34 en permutación; restar 0,02 → IoU 0,56 | **Riesgo real para La Mojana (L2A)** |
| Neblina | Neblina del 25 % → IoU 0,08 | Necesita la máscara de nubes |
| Pocos parámetros (353) | Con 450.000 ejemplos hay ~1.300 por parámetro | Poco riesgo de sobreajuste |

---

## 7. Por qué se tomó cada decisión

| Decisión | Por qué | Alternativa descartada |
|---|---|---|
| Dividir por **evento** | Píxeles vecinos se parecen: al azar se infla el IoU en +0,15 (prueba 7) | División al azar por píxel |
| Bolivia como prueba | Es el evento más cercano a Colombia (trópico, llanura aluvial), y se mira una sola vez | Usar el conjunto de prueba oficial de Sen1Floods11, que mezcla eventos |
| Muestreo balanceado (1.500 + 1.500 por recorte) | El agua es el 11 %: sin balancear, "nunca agua" acierta el 89 % | Pesos por clase (equivalente; elegimos balancear para que cada recorte pese igual) |
| **IoU** como criterio | No lo infla la tierra y es el estándar en mapeo de agua | Exactitud global (engaña con desbalance) |
| NDWI > **0** | Umbral físico (McFeeters, 1996): agua si verde > NIR | — |
| Umbral **aprendido** para los supervisados (0,83–0,90) | El muestreo balanceado (42 % de agua) infla las probabilidades. 0,895 en la escala de entrenamiento equivale a ~0,59 de probabilidad real: con momios ×(0,11/0,89)/(0,42/0,58) ≈ ×0,17, 8,5 → 1,4 | Dejarlo en 0,5 |
| Elegir el umbral **fuera de pliegue** | Elegirlo con los mismos datos de entrenamiento lo sesgaría | Umbral sobre datos de entrenamiento |
| Comparar 9 modelos | Una escalera: regla → umbral aprendido → no supervisado → lineal → árboles → red. Cada escalón tiene que ganarle al anterior | Probar solo el más complejo |
| Bootstrap **por recorte** | Los píxeles no son independientes; por píxel, los intervalos saldrían falsamente estrechos | Bootstrap por píxel |
| **No** reelegir el modelo después de ver Bolivia | Elegir mirando la prueba la convierte en entrenamiento | Cambiar a `hgb` o al umbral 0,5 tras ver el resultado |

**Qué cambiaríamos en la próxima corrida** (decidido antes de mirar la prueba): elegir **el modelo más
simple cuyo intervalo se cruce con el del mejor**. Con esa regla habría salido `logistica` o `hgb`, no
`rf`.

---

## 8. El modelo de riesgo municipal ("si el vecino se inundó…")

Es el paso que sigue y usa la base de datos del paso 1. Variables candidatas:

- **Historial:** inundaciones en los últimos 5 años (ya están en `dataset_mpio_anio`).
- **Territorio:** % del municipio en la huella IGAC 2010–2011, profundidad IDEAM (TR10), pendiente.
- **Rezago espacial:** proporción de municipios vecinos inundados **el año anterior**, con vecinos
  definidos como los que comparten frontera.

El modelo sería `P(inundación en el municipio i, año t | historial, territorio, vecinos en t−1)`, con
regresión logística (coeficientes legibles) frente a gradient boosting.

**Trampa a evitar:** usar "el vecino se inundó **el mismo año**" sirve para describir lo que pasó, pero no
para predecir, porque ese dato no existe antes del evento. Para predecir solo se usa t−1.
**Validación:** temporal (entrenar hasta 2017 y probar en 2018–2020), y además por regiones.

---

## 9. Uso práctico

### ¿Quién lo usaría y qué preguntas responde?

| Usuario | Pregunta que puede hacer | Lo que responde el modelo |
|---|---|---|
| UNGRD / consejo municipal de gestión del riesgo | ¿Cuántas hectáreas quedaron bajo el agua en mi municipio después del evento? | Mapa de agua nueva + hectáreas por municipio |
| Alcaldía / IGAC | ¿La inundación de hoy cubre la misma zona que la de 2011? | Cruce con la huella IGAC (paso 3 del plan original) |
| Gremios agrícolas / aseguradoras (arroz en La Mojana) | ¿Qué parte de los cultivos quedó cubierta? | Agua nueva cruzada con capas de cultivos |
| Planeación (POT) | ¿Qué zonas se inundan una y otra vez? | Superposición de varios eventos |

**Lo que NO puede responder:** la profundidad del agua; si hay personas; el agua debajo de vegetación o
de árboles; qué pasa bajo las nubes (esas zonas se marcan como *sin información*); ni nada en tiempo
real (Sentinel-2 pasa cada ~5 días).

### ¿Cómo lo usaría alguien?

1. Elige una zona (un rectángulo de coordenadas) y dos fechas: antes y después del evento.
2. El sistema descarga las dos imágenes Sentinel-2 (paso 2), aplica el modelo (paso 4) y entrega:
   el mapa de agua nueva, las hectáreas y el porcentaje de la zona sin información por nubes.
3. **Una persona revisa** el mapa antes de tomar decisiones.

### Datos de prueba que faltan (más allá de Sen1Floods11)

Nuestra prueba (Bolivia) dice que el modelo funciona **en otro evento de Sen1Floods11**. Eso no garantiza
que funcione **en Colombia**. Para afirmarlo haría falta:

1. **Etiquetas propias de Colombia.** Dibujar a mano unos 20 recortes de La Mojana, por ejemplo en QGIS,
   y medir el IoU allí. Es la prueba más honesta y la más valiosa.
2. **Mapas oficiales de eventos colombianos.** Delimitaciones de Copernicus EMS o UNOSAT de inundaciones
   en Colombia (hay que verificar cuáles existen para La Mojana 2021–2022), y la huella IGAC 2010–2011,
   aunque esa época es anterior a Sentinel-2.
3. **Casos difíciles propios de Colombia:** sombras de montaña en los Andes (se confunden con agua),
   ciénagas permanentes (son agua, pero no inundación), ríos muy turbios (el Magdalena), techos y asfalto
   oscuros en ciudades, y quemas.
4. **La misma escena en L1C**, para medir el cambio de dominio frente a L2A (prueba 3).

### ¿Cómo publicarlo para que otros lo usen?

Entendemos que "Home Office" se refiere a **Hugging Face**. Si era otra plataforma, el plan cambia poco:

1. **Hugging Face Spaces** (gratis): un repositorio con `app.py` (Streamlit o Gradio), `requirements.txt` y
   el modelo. Conviene subir `hgb` (1 MB) o `red_neuronal` (10 KB), no `rf` (110 MB, y además falla). La
   app recibe la zona y las fechas, descarga Sentinel-2 y muestra el mapa.
2. **Hugging Face Hub (modelo):** subir el `.joblib` con una **ficha del modelo** (*model card*) que diga
   con qué datos se entrenó, el IoU en Bolivia, las limitaciones (L1C vs. L2A, nubes, vegetación) y que
   requiere revisión humana.
3. **Streamlit Community Cloud:** se conecta directo al repositorio de GitHub. Es la opción más simple.
4. Si se refería a **Microsoft Office** (Excel, Power BI): ahí no corre el modelo, pero sí se pueden
   llevar sus resultados. El paso 4 ya exporta un GeoTIFF y un JSON; se agregaría un CSV de hectáreas por
   municipio para abrirlo en Excel o en Power BI.

Lo que queda pendiente antes de publicar: construir la app (paso 5 del plan) y la ficha del modelo.
