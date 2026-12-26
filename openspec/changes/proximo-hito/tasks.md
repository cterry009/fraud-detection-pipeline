# Próximo hito

**Hito:** Dejar el repo publicable y visible: documentación cerrada, resultados reproducibles y enlazado desde perfil de GitHub y CV
**Avance estimado del proyecto:** 70 %

> Figuras que genera realmente `run_pipeline.py` en `results/figuras/`: `pr_rf_smote.png`, `pr_rf_class_weight.png`, `pr_xgb_smote.png`, `pr_xgb_scale_pos_weight.png`, `confusion_best.png`, `threshold_analysis.png`. `results/metrics.json` tiene la forma `{"variants": {<4 variantes>: {precision, recall, f1, roc_auc, auc_pr}}, "best": str, "scale_pos_weight_used": float}`.

## Tareas
- [x] Añadir `scripts/verify_results.py` que (opcionalmente con `--run`) ejecute `run_pipeline.py` y compruebe que `results/metrics.json` tiene en `variants` las 4 claves `RF_SMOTE`, `RF_class_weight`, `XGB_SMOTE`, `XGB_scale_pos_weight`, cada una con `precision/recall/f1/roc_auc/auc_pr` numéricas en [0, 1], que `best` es una de ellas y que las 6 figuras listadas arriba existen y pesan > 0 bytes. Sin dependencias nuevas (solo stdlib).
      Criterio: tras `venv\Scripts\python run_pipeline.py`, `venv\Scripts\python scripts/verify_results.py` imprime `OK` y sale con código 0; si se renombra temporalmente una figura o se borra una clave del JSON, imprime qué falta y sale con código 1.
- [x] Añadir al README una sección `## Figuras` (después de `## Resultados`) con un índice de las 6 figuras reales: una línea por figura con enlace Markdown relativo `[nombre](results/figuras/<archivo>.png)` + una línea de descripción. No tocar otras secciones ni el código.
      Criterio: `python -c "import re,os;t=open('README.md',encoding='utf-8').read();assert '## Figuras' in t;l=set(re.findall(r'\]\((results/figuras/[^)]+\.png)\)',t));assert len(l)==6 and all(os.path.exists(p) for p in l),l;print('OK')"` imprime `OK` (las 6 figuras ya están en `results/figuras/`).
- [ ] (Manual, Cristo) Crear `AGENTS.md` y `CLAUDE.md` locales (stack, comandos, dónde viven datos/resultados, regla de no commitear `data/creditcard.csv`). Los agentes automáticos no crean estos archivos y van en `.gitignore` (son locales, no viajan por git).
      Criterio: existen localmente `AGENTS.md` y `CLAUDE.md`; `Select-String AGENTS.md CLAUDE.md` encuentra el enlace; `Select-String creditcard.csv AGENTS.md` encuentra la regla; `git check-ignore AGENTS.md CLAUDE.md` los lista.
- [ ] (manual) Fijar el repo en el perfil de GitHub y poner descripción y topics `fraud-detection`, `machine-learning`, `xgboost`, `imbalanced-data`.
      Criterio: `gh repo view fraud-detection-pipeline --json repositoryTopics,description` muestra los 4 topics y una descripción no vacía.
- [ ] (manual) Añadir al CV la entrada 'Pipeline de detección de fraude' con 2 bullets (desbalance 0.17 %, AUC-PR 0.838 con XGBoost + scale_pos_weight) y enlace al repo.
      Criterio: una búsqueda de `fraud-detection-pipeline` y `0.838` en el archivo versionado del CV encuentra ambas cadenas.
