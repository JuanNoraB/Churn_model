# Random Forest — Guía Completa

## 1. ¿Qué es un Árbol de Decisión? (La base de todo)

Antes de entender Random Forest, necesitas entender un árbol de decisión.

Imagina que eres médico y quieres saber si un paciente tiene diabetes. Haces preguntas en cascada:

```
¿Glucosa > 140?
    ├── SÍ → ¿Edad > 45?
    │         ├── SÍ → DIABÉTICO (hoja)
    │         └── NO → ¿BMI > 30? → ...
    └── NO → ¿Presión > 80?
              ├── SÍ → ...
              └── NO → SANO (hoja)
```

Cada nodo hace una pregunta sobre una variable. El árbol aprende **qué preguntas hacer y en qué orden** para clasificar mejor los datos.

**Problema del árbol solo:** si lo dejas crecer sin límite, memoriza el dataset de entrenamiento perfectamente pero falla en datos nuevos (overfitting). Es como un estudiante que memoriza el examen anterior pero no entiende el tema.

---

## 2. ¿Qué es Random Forest?

Random Forest resuelve el overfitting con dos ideas simples:

### Idea 1: Bagging (Bootstrap Aggregating)
En vez de entrenar UN árbol con todos los datos, entrena **N árboles**, cada uno con una muestra aleatoria con reemplazo del dataset.

**Analogía:** Tienes 1000 fotos de perros y gatos. En vez de preguntarle a un solo experto, le preguntas a 300 expertos distintos, cada uno vio solo 700 fotos aleatorias. Al final, la clasificación es por votación mayoritaria.

### Idea 2: Feature Randomness
En cada split de cada árbol, no evalúa TODAS las variables disponibles, sino solo un subconjunto aleatorio (`max_features`).

**¿Por qué?** Para que los árboles sean **diferentes entre sí**. Si todos usaran las mismas variables, votarían igual y no habría beneficio. La diversidad entre árboles es lo que hace al bosque robusto.

### El resultado final
```
Árbol 1: → CHURN
Árbol 2: → NO CHURN
Árbol 3: → CHURN
Árbol 4: → CHURN
Árbol 5: → NO CHURN
...
Árbol 300: → CHURN

Votación: 210 votos CHURN vs 90 votos NO CHURN → Predicción: CHURN
```

---

## 3. Parámetros Explicados

### `n_estimators` — Número de árboles
- **¿Qué hace?** Cuántos árboles construye el bosque.
- **Efecto:** Más árboles = predicciones más estables y robustas, pero más lento.
- **Analogía:** Es como encuestar a más personas para una votación. Con 5 personas hay mucha varianza; con 300, el resultado es más confiable.
- **Valores típicos:** 100–500. Después de cierto punto (suele ser ~200-300) el beneficio marginal es mínimo.
- **En tu caso:** El mejor fue 300.

---

### `max_depth` — Profundidad máxima del árbol
- **¿Qué hace?** Limita cuántos niveles de preguntas puede hacer cada árbol.
- **Efecto:**
  - `None` (sin límite): árbol crece hasta que cada hoja tenga un solo dato → overfitting severo.
  - `5`: árbol solo puede hacer 5 preguntas en cascada → más simple, más generalizable.
- **Analogía:** Es como decirle a un investigador "solo puedes hacer 5 preguntas antes de dar tu veredicto". Lo obliga a usar solo las preguntas más importantes.
- **En tu caso:** El mejor fue `5` — árboles poco profundos, lo que sugiere que el modelo está siendo muy conservador.

---

### `min_samples_split` — Mínimo de muestras para dividir un nodo
- **¿Qué hace?** Un nodo solo se divide si tiene al menos este número de muestras.
- **Efecto:** Valores altos = árboles más simples, menos overfitting.
- **Analogía:** "Solo hago una pregunta si tengo al menos 5 pacientes que la respondan. Si tengo 2, no vale la pena dividir."
- **Valores típicos:** 2 (default) a 20.
- **En tu caso:** El mejor fue `5`.

---

### `min_samples_leaf` — Mínimo de muestras en una hoja
- **¿Qué hace?** Una hoja (decisión final) debe tener al menos este número de muestras.
- **Efecto:** Similar a `min_samples_split` pero controla el tamaño final de las hojas.
- **Analogía:** "Solo puedo dar un veredicto si respaldo mi decisión con al menos N casos."
- **En tu caso:** El mejor fue `1` (default) — las hojas pueden tener un solo dato.

---

### `max_features` — Features evaluadas por split
- **¿Qué hace?** En cada nodo, en vez de evaluar TODAS las variables, evalúa solo un subconjunto aleatorio.
- **Opciones:**
  - `'sqrt'`: evalúa √(total_features). Con 7 features → evalúa ~2-3 por split.
  - `'log2'`: evalúa log2(total_features). Con 7 features → evalúa ~2-3 por split.
- **¿Por qué importa?** Garantiza diversidad entre árboles. Si todos usaran las mismas variables fuertes, los 300 árboles serían casi idénticos.
- **En tu caso:** El mejor fue `'log2'`.

---

### `class_weight='balanced'`
- **¿Qué hace?** Calcula automáticamente pesos inversamente proporcionales a la frecuencia de cada clase.
- **Fórmula:** `peso_clase = n_total / (n_clases × n_muestras_clase)`
- **Con tu desbalanceo 93/7:**
  - Clase 0 (no churn, 7106 muestras): peso ≈ 0.53
  - Clase 1 (churn, 494 muestras): peso ≈ 7.7
- **Efecto:** Cada error en un cliente churn "duele" ~7.7x más que un error en no-churn. Obliga al modelo a prestarle atención a la clase minoritaria.

---

## 4. Métricas — ¿Qué significa cada una?

Contexto: tu modelo predijo sobre 7600 clientes de entrenamiento.

### Matriz de Confusión (base de todo)

```
                    Predicho NO    Predicho SÍ
Real NO (7106)          TP=4832        FP=2274
Real SÍ  (494)          FN=178         TP=316
```

- **TP (True Positive):** Predijo churn y sí era churn. ✅
- **TN (True Negative):** Predijo no-churn y no era churn. ✅
- **FP (False Positive):** Predijo churn pero no era churn. ❌ (alarma falsa)
- **FN (False Negative):** Predijo no-churn pero sí era churn. ❌ (cliente perdido sin avisar)

---

### Accuracy = 0.68
```
Accuracy = (TP + TN) / Total = (4832 + 316) / 7600 = 0.68
```
**Interpretación:** El modelo acertó el 68% de los casos.

**¿Por qué no usarla como métrica principal?** Con 93/7, un modelo que diga SIEMPRE "no churn" tendría 93% de accuracy. La accuracy miente con clases desbalanceadas.

---

### Precision = 0.12 (clase churn)
```
Precision = TP / (TP + FP) = 316 / (316 + 2274) = 0.12
```
**Interpretación:** De todos los clientes que el modelo marcó como "va a hacer churn", solo el 12% realmente lo hizo.

**¿Cuándo importa?** Cuando el costo de una alarma falsa es alto. Ej: si por cada alerta llamas al cliente con una oferta costosa, quieres que la mayoría de alertas sean correctas.

**Tu valor (0.12) es muy bajo** — el modelo genera muchas falsas alarmas.

---

### Recall = 0.64 (clase churn)
```
Recall = TP / (TP + FN) = 316 / (316 + 178) = 0.64
```
**Interpretación:** De todos los clientes que REALMENTE hicieron churn, el modelo detectó el 64%.

**¿Cuándo importa?** Cuando el costo de no detectar un caso positivo es alto. Ej: en churn, perder un cliente sin haberlo detectado es más costoso que llamar a alguien innecesariamente.

**Tu valor (0.64) es aceptable** — detecta 6 de cada 10 churners.

---

### F1-Score = 0.20 (clase churn)
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
   = 2 × (0.12 × 0.64) / (0.12 + 0.64) = 0.20
```
**Interpretación:** Media armónica entre Precision y Recall. Penaliza si cualquiera de los dos es muy bajo.

**Tu valor (0.20) es bajo** principalmente porque Precision es muy baja (0.12). El modelo detecta churners pero con demasiadas falsas alarmas.

---

### Macro avg vs Weighted avg

- **Macro avg:** promedio simple de las métricas de cada clase (0 y 1). No considera el tamaño de las clases.
- **Weighted avg:** promedio ponderado por el tamaño de cada clase. Con 93/7, está dominado por la clase 0.

Para churn, **siempre enfócate en las métricas de la clase 1 (churn)**, no en los promedios.

---

## 5. ¿Por qué no mejoró al pasar de 30 a 250 iteraciones?

`RandomizedSearchCV` con `n_iter=30` ya explora 30 combinaciones aleatorias. Al subir a 250, exploras más del espacio pero si el **espacio de búsqueda tiene pocas combinaciones únicas** o si el modelo tiene un **techo de rendimiento** con las features actuales, no mejora.

En tu caso, el problema es posiblemente que:
1. Solo tienes 7 features — el modelo tiene poca información.
2. `max_depth=5` es el mejor pero es muy limitado → el bosque no puede aprender patrones complejos.
3. El desbalanceo 93/7 sigue siendo difícil incluso con `class_weight='balanced'`.

---

## 6. ¿Cómo mejorar los resultados?

1. **Ajustar el umbral de decisión** — por defecto es 0.5, bajarlo a 0.3 aumenta Recall a costa de Precision.
2. **Probar otros modelos** — XGBoost generalmente supera a RF en datasets tabulares desbalanceados.
3. **Revisar las features** — ¿hay variables que no se están usando que podrían aportar?
4. **Ampliar el espacio de hiperparámetros** — probar `max_depth` más grandes (30, 50, None con `min_samples_leaf` mayor).
