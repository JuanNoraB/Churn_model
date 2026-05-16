# XGBoost — Guía Completa y Profunda

## 1. El problema que XGBoost resuelve

Antes de XGBoost, existía **Gradient Boosting**. Para entender XGBoost debes entender primero el concepto de Boosting y cómo lo lleva al extremo.

---

## 2. Boosting vs Bagging — La diferencia fundamental

Random Forest usa **Bagging**: construye N árboles **independientes en paralelo** y vota.

XGBoost usa **Boosting**: construye árboles **en secuencia**, donde cada árbol **corrige los errores del anterior**.

### Analogía del estudiante

**Bagging (Random Forest):**
- Tienes 300 estudiantes. Cada uno estudia una parte diferente del temario.
- En el examen, todos responden y gana la respuesta mayoritaria.
- Los estudiantes no se comunican entre sí.

**Boosting (XGBoost):**
- Tienes 1 estudiante que hace el examen.
- Revisas qué preguntas falló.
- El siguiente estudiante se especializa **solo en esas preguntas fallidas**.
- El tercero se especializa en lo que el segundo sigue fallando.
- Al final, sumas las respuestas de todos ponderadas por su confianza.

---

## 3. ¿Cómo funciona Gradient Boosting paso a paso?

### Paso 1: Predicción inicial
El modelo empieza con una predicción simple — generalmente la media de la variable objetivo (o log-odds para clasificación).

```
Predicción inicial: P(churn) = 0.07 para todos los clientes
```

### Paso 2: Calcular residuales (errores)
Para cada cliente, calcula qué tan equivocado estás:

```
Cliente A: churn real=1, predicho=0.07 → residual = 1 - 0.07 = 0.93 (subestimé mucho)
Cliente B: churn real=0, predicho=0.07 → residual = 0 - 0.07 = -0.07 (casi bien)
```

### Paso 3: Entrenar un árbol sobre los residuales
El siguiente árbol **no predice churn directamente**, predice los **residuales** — es decir, aprende dónde se equivocó el modelo anterior.

### Paso 4: Actualizar predicción
```
Nueva predicción = predicción anterior + (tasa_aprendizaje × predicción_árbol_nuevo)
```

La `tasa_aprendizaje` (`learning_rate`) controla cuánto le creemos a cada árbol nuevo. Si es muy alta, el modelo aprende rápido pero puede pasarse; si es baja, aprende despacio pero de forma más estable.

### Paso 5: Repetir
Repetir pasos 2-4 por `n_estimators` iteraciones. Cada árbol corrige los errores acumulados de todos los anteriores.

---

## 4. ¿Qué hace XGBoost diferente al Gradient Boosting clásico?

XGBoost (eXtreme Gradient Boosting) es una implementación optimizada que añade:

### 4.1 Regularización L1 y L2
El Gradient Boosting clásico puede hacer overfitting porque no penaliza la complejidad del modelo. XGBoost añade términos de regularización directamente en la función de pérdida:

```
Loss = Error_predicción + λ×(suma de pesos²) + α×(suma de |pesos|)
```

- **λ (lambda):** regularización L2 — penaliza pesos grandes
- **α (alpha):** regularización L1 — puede llevar pesos a exactamente 0 (feature selection implícita)

### 4.2 Aproximación de segundo orden (Taylor expansion)
El Gradient Boosting clásico usa solo el gradiente (primera derivada) para saber hacia dónde moverse. XGBoost usa también la **segunda derivada (hessiana)** para saber cómo de rápido cambia el gradiente. Esto permite encontrar el split óptimo de forma más precisa con menos iteraciones.

### 4.3 Manejo nativo de valores nulos
XGBoost aprende automáticamente hacia qué rama mandar los datos con valores nulos durante el entrenamiento. No necesitas imputar obligatoriamente.

### 4.4 Column subsampling (como Random Forest)
En cada árbol puede usar solo un subconjunto aleatorio de features (`colsample_bytree`), añadiendo diversidad similar al RF.

### 4.5 Paralelismo y cache efficiency
A diferencia del GB clásico que es inherentemente secuencial, XGBoost paraleliza la búsqueda de splits óptimos dentro de cada árbol usando todos los cores disponibles.

---

## 5. Parámetros Explicados a Fondo

### `n_estimators` — Número de árboles (rondas de boosting)
- **¿Qué es?** Cuántos árboles secuenciales construye.
- **Efecto:** Más árboles = modelo más complejo, puede overfit si `learning_rate` es alta.
- **Relación con learning_rate:** Si bajas `learning_rate`, necesitas más `n_estimators` para compensar.
- **Regla práctica:** `learning_rate=0.1` + `n_estimators=200` ≈ `learning_rate=0.01` + `n_estimators=2000`
- **Valores típicos:** 100–1000

---

### `max_depth` — Profundidad máxima de cada árbol
- **¿Qué es?** Cuántos niveles puede tener cada árbol del ensemble.
- **Diferencia con RF:** En XGBoost los árboles son intencionalmente **poco profundos** (3-7). En RF pueden ser profundos porque el bagging controla el overfitting. En boosting, árboles profundos + muchas iteraciones = overfitting grave.
- **Analogía:** Cada árbol en XGBoost es un "aprendiz especialista" — sabe poco pero en un área concreta. La sabiduría colectiva emerge de la secuencia, no de la profundidad individual.
- **Valores típicos:** 3–10. El default (6) suele funcionar bien.

---

### `learning_rate` (eta) — Tasa de aprendizaje
- **¿Qué es?** Cuánto "peso" le damos a cada árbol nuevo al actualizar la predicción.
- **Fórmula:** `predicción += learning_rate × predicción_árbol_nuevo`
- **Efecto:**
  - Alto (0.3): aprende rápido, riesgo de overfitting, necesita menos árboles
  - Bajo (0.01): aprende lento, más robusto, necesita más árboles
- **Analogía:** Es como el volumen con el que escuchas a cada nuevo "asesor". Con volumen alto, el último consejo lo cambia todo. Con volumen bajo, cada consejo suma sutilmente.
- **Valores típicos:** 0.01–0.3. Para producción suele usarse 0.05–0.1.

---

### `subsample` — Fracción de datos por árbol
- **¿Qué es?** Qué fracción del dataset de entrenamiento usa cada árbol.
- **Efecto:** Similar al bagging de RF — introduce estocasticidad que reduce overfitting.
- **Ejemplo:** `subsample=0.8` → cada árbol ve el 80% de las filas aleatoriamente.
- **Valores típicos:** 0.6–1.0. No bajar de 0.5.

---

### `colsample_bytree` — Fracción de features por árbol
- **¿Qué es?** Qué fracción de las columnas (features) usa cada árbol.
- **Efecto:** Similar a `max_features` en RF — diversifica los árboles.
- **Ejemplo:** Con 7 features y `colsample_bytree=0.8` → cada árbol usa ~5-6 features.
- **Variantes:**
  - `colsample_bytree`: una fracción para todo el árbol
  - `colsample_bylevel`: fracción por nivel del árbol
  - `colsample_bynode`: fracción por nodo (más granular)
- **Valores típicos:** 0.6–1.0

---

### `scale_pos_weight` — Peso de la clase positiva (CLAVE para churn)
- **¿Qué es?** Factor de escala para los gradientes de la clase positiva (churn=1).
- **Fórmula recomendada:** `scale_pos_weight = n_negativos / n_positivos`
- **Tu caso:** `7106 / 494 ≈ 14.4`
- **Efecto:** Multiplica el gradiente de cada ejemplo positivo por este factor, haciéndolo "pesar" más en el aprendizaje.
- **Diferencia con class_weight en RF:** En RF el peso afecta la función de impureza (Gini) en cada split. En XGBoost afecta directamente el gradiente, que es más matemáticamente preciso.
- **Analogía:** Es como si en el juicio, el juez dijera "cada error con un cliente que hace churn cuenta como 14 errores normales".

---

### `eval_metric` — Métrica de evaluación interna
- **`'logloss'`:** Log-loss (entropía cruzada binaria) — estándar para clasificación binaria.
- **`'auc'`:** Área bajo la curva ROC.
- **`'aucpr'`:** Área bajo la curva Precision-Recall — **mejor para clases desbalanceadas**.
- **`'error'`:** Tasa de error (1 - accuracy).

---

### `min_child_weight` — Peso mínimo de los nodos hoja
- **¿Qué es?** La suma mínima de los pesos (hessianos) que debe tener un nodo hoja para crearse.
- **Efecto:** Valores altos = árbol más conservador, menos overfitting.
- **Analogía:** "Solo creo una rama si respaldo la decisión con suficiente evidencia estadística."
- **Valores típicos:** 1–10. Default es 1.

---

### `gamma` (min_split_loss) — Ganancia mínima para dividir
- **¿Qué es?** Un nodo solo se divide si la ganancia en la función de pérdida supera este umbral.
- **Efecto:** Regularización que poda el árbol durante la construcción (no después).
- **Valores típicos:** 0–5. Default es 0 (sin restricción).

---

## 6. La función de pérdida de XGBoost

XGBoost optimiza:

```
Objetivo = Σ L(yi, ŷi) + Σ Ω(fk)
```

Donde:
- `L(yi, ŷi)`: pérdida entre valor real y predicho (ej: log-loss para clasificación)
- `Ω(fk)`: término de regularización del árbol k
- `Ω(f) = γT + (1/2)λ||w||²`
  - `T`: número de hojas
  - `w`: pesos de las hojas
  - `γ`: penalización por número de hojas
  - `λ`: penalización L2 sobre pesos

En cada iteración, XGBoost encuentra el árbol que **minimiza este objetivo** usando las derivadas de primer y segundo orden de `L`.

---

## 7. ¿Por qué XGBoost suele superar a Random Forest en datos tabulares?

| Aspecto | Random Forest | XGBoost |
|---|---|---|
| Estrategia | Paralelo (bagging) | Secuencial (boosting) |
| Corrección de errores | No, cada árbol es independiente | Sí, cada árbol corrige al anterior |
| Regularización | Solo `max_depth`, `min_samples` | L1, L2, gamma, subsample, colsample |
| Datos desbalanceados | `class_weight` | `scale_pos_weight` (más preciso) |
| Velocidad | Más rápido en training | Más lento pero más preciso |
| Overfitting | Naturalmente resistente | Necesita tuning cuidadoso |
| Features no informativas | Las ignora bien | Las puede explotar si no se regulariza |

En datasets tabulares con desbalanceo (como churn), XGBoost suele ganar porque el boosting puede enfocarse iterativamente en los churners difíciles de clasificar.

---

## 8. Interpretación de resultados esperados para Churn

### Resultados del RandomForest (referencia)
```
clase_1 (churn): precision=0.12, recall=0.64, f1=0.20
```

### ¿Qué esperar de XGBoost?
XGBoost debería mejorar principalmente la **Precision** sin sacrificar demasiado Recall:
```
Objetivo realista: precision=0.20-0.35, recall=0.55-0.70, f1=0.30-0.45
```

Si los resultados son similares o peores, el problema no es el modelo sino los datos — posiblemente las 7 features no tienen suficiente poder predictivo para diferenciar churners.

---

## 9. Checklist de diagnóstico

Si XGBoost también da F1 bajo en clase 1:

- [ ] ¿Hay features con alta correlación con churn que no están incluidas?
- [ ] ¿Se aplicó el scaler correctamente solo en train?
- [ ] ¿El `scale_pos_weight` refleja el ratio real del dataset?
- [ ] ¿Estás evaluando en train o en validación CV?
- [ ] ¿El umbral de decisión (0.5 default) es el óptimo para tu caso de negocio?

---

## 10. Ajuste del umbral de decisión

Por defecto, XGBoost predice clase 1 si `P(churn) > 0.5`. Con datos desbalanceados, puede ser mejor bajar este umbral:

```python
y_prob = modelo.predict_proba(X)[:, 1]

# Probar diferentes umbrales
for umbral in [0.3, 0.4, 0.5]:
    y_pred = (y_prob >= umbral).astype(int)
    print(f"Umbral {umbral}:")
    print(classification_report(y_real, y_pred))
```

- **Umbral bajo (0.3):** más Recall, menos Precision — detectas más churners pero con más falsas alarmas
- **Umbral alto (0.6):** más Precision, menos Recall — solo alertas muy confiables pero pierdes churners

La elección depende del negocio: ¿es más caro perder un cliente o hacer una campaña de retención innecesaria?
