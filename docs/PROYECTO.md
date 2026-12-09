# fraud-detection-pipeline — Planteamiento del proyecto

**Repositorio:** `personal/fraud-detection-pipeline` (`cterry009`) · **Versión:** 1.0 · **Fecha:** 2026-12-08

## 1. Motivación y problema
En detección de fraude financiero, el desbalance extremo de clases (alrededor de 0.17% de transacciones fraudulentas) vuelve engañosa la exactitud (*accuracy*) y puede inflar el ROC-AUC incluso en clasificadores con baja sensibilidad. El proyecto construye un pipeline reproducible para comparar estrategias de manejo de desbalance y analizar el punto de corte en función del costo operativo entre falsos negativos y falsos positivos.

## 2. Objetivos específicos
- **OE1:** Generar y preprocesar de forma estratificada un flujo sintético de 80 000 transacciones con estructura compatible con `mlg-ulb/creditcardfraud` (`136` fraudes, `0.17%`).
- **OE2:** Comparar sistemáticamente 4 variantes: `{RandomForest, XGBoost}` × `{SMOTE sobre train, class_weight / scale_pos_weight}`.
- **OE3:** Evaluar mediante **AUC-PR** (métrica principal bajo desbalance severo), Precision, Recall, F1, ROC-AUC y matriz de confusión.
- **OE4:** Producir análisis de umbral (*threshold tuning*) en `results/figuras/threshold_analysis.png` en lugar de asumir `0.5` por defecto.

## 3. Hipótesis y criterios de verificación
- La métrica **AUC-PR** discrimina mejor que ROC-AUC el rendimiento útil bajo `0.17%` de positivos.
- El ajuste de pesos (`scale_pos_weight` en XGBoost) evita generar muestras sintéticas de SMOTE sin sacrificar desempeño frente a `XGBoost + SMOTE`.
- Todo valor publicado proviene de `results/metrics.json` y `results/figuras/`.

## 4. Alcance y límites
- **Dentro:** datos tabulares sintéticos reproducibles (o dataset real local siguiendo `data/README.md`), entrenamiento/evaluación clásica en scikit-learn + XGBoost + imbalanced-learn.
- **Fuera:** despliegue en streaming de baja latencia o calibración sobre datos reales privados sin anonimización.

## 5. Reproducción
```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python run_pipeline.py
```
