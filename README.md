# fraud-detection-pipeline

Pipeline completo de detección de fraude en transacciones con tarjeta de
crédito, con manejo correcto de un desbalance de clases severo (~0.17% de
fraude) y análisis de umbral orientado a costo de negocio.

> **Sobre el dataset**: este repo usa un dataset **sintético** que imita la
> estructura del dataset real de Kaggle (`mlg-ulb/creditcardfraud`). Ver
> [`data/README.md`](data/README.md) para el detalle y cómo usar el real.

## Qué hace

1. **Carga y preprocesamiento** (`src/data_processing.py`): split
   estratificado (crítico dado el desbalance), escalado de `Amount`/`Time`
   (las `V1`-`V28` ya vienen normalizadas por el PCA original del dataset).
2. **Resampling** (`src/resampling.py`): SMOTE (solo sobre train) y
   `class_weight='balanced'` / `scale_pos_weight` como alternativas.
3. **Modelos** (`src/model.py`): RandomForest y XGBoost, cada uno probado con
   SMOTE y con pesos de clase — 4 variantes en total.
4. **Evaluación** (`src/evaluate.py`): AUC-PR (la métrica correcta bajo
   desbalance severo, más informativa que ROC-AUC aquí), curva
   precision-recall, matriz de confusión anotada en términos de negocio, y
   análisis de umbral (precision/recall vs. threshold) para justificar el
   punto de corte final en vez de usar 0.5 por defecto.

## Uso

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python run_pipeline.py
```

Esto genera (si no existe) `data/creditcard.csv` sintético, entrena las 4
variantes, y guarda métricas en `results/metrics.json` y figuras en
`results/figuras/`.

## Resultados

Sobre el dataset sintético (80,000 transacciones, 136 fraudes = 0.17%),
comparando las 4 variantes {RandomForest, XGBoost} x {SMOTE, class_weight}:

| Variante             | Precision | Recall | F1    | ROC-AUC | **AUC-PR** |
|----------------------|-----------|--------|-------|---------|------------|
| RF + SMOTE            | 0.733     | 0.407  | 0.524 | 0.976   | 0.645      |
| RF + class_weight     | 1.000     | 0.148  | 0.258 | 0.978   | 0.722      |
| XGBoost + SMOTE       | 0.697     | 0.852  | 0.767 | 0.996   | 0.832      |
| **XGBoost + scale_pos_weight** | **0.875** | **0.778** | **0.824** | **0.994** | **0.838** |

**Ganador: XGBoost + `scale_pos_weight`** (AUC-PR = 0.838). Es la métrica
correcta aquí porque con un desbalance de 0.17% el ROC-AUC es engañosamente
alto incluso para modelos mediocres (ver `RF + class_weight`, que tiene
ROC-AUC 0.978 pero solo detecta el 15% de los fraudes reales).

Hallazgos:
- **RF + class_weight** es el caso más ilustrativo del riesgo de mirar solo
  precision: 100% precision pero solo 14.8% recall — deja pasar la mayoría
  del fraude real. Buen ejemplo de por qué el umbral y la métrica importan
  más que "accuracy" en este dominio.
- **XGBoost** superó a **RandomForest** en ambas variantes de resampling,
  con mejor equilibrio precision/recall.
- **SMOTE vs. `scale_pos_weight`** dieron resultados similares en XGBoost;
  `scale_pos_weight` ganó por un margen pequeño y es más barato
  computacionalmente (no genera muestras sintéticas adicionales).
- El análisis de umbral (`results/figuras/threshold_analysis.png`) muestra
  el trade-off precision/recall en función del threshold para el modelo
  ganador — el punto de corte final debería elegirse según el costo relativo
  de un falso negativo (fraude no detectado) vs. un falso positivo (alerta
  innecesaria), no fijarse en 0.5 por defecto.

Figuras completas en [`results/figuras/`](results/figuras/), métricas en
[`results/metrics.json`](results/metrics.json).

## Figuras

Índice de las figuras que genera `run_pipeline.py` en `results/figuras/`:

- [pr_rf_smote](results/figuras/pr_rf_smote.png)
  Curva precision-recall de RandomForest con SMOTE.
- [pr_rf_class_weight](results/figuras/pr_rf_class_weight.png)
  Curva precision-recall de RandomForest con `class_weight`.
- [pr_xgb_smote](results/figuras/pr_xgb_smote.png)
  Curva precision-recall de XGBoost con SMOTE.
- [pr_xgb_scale_pos_weight](results/figuras/pr_xgb_scale_pos_weight.png)
  Curva precision-recall de XGBoost con `scale_pos_weight`.
- [confusion_best](results/figuras/confusion_best.png)
  Matriz de confusión del modelo ganador con umbral 0.5.
- [threshold_analysis](results/figuras/threshold_analysis.png)
  Trade-off precision/recall en función del umbral para el modelo ganador.
