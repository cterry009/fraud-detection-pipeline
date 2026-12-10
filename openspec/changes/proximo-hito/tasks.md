# Próximo hito (aprobado por Cristo 2026-12-10)

**Hito:** Dejar el repo publicable y visible: documentación cerrada, resultados reproducibles y enlazado desde perfil de GitHub y CV
**Avance estimado del proyecto:** 70 %

## Tareas
- [ ] Cerrar el README.md: arreglar el enlace truncado de `results/figuras/` y añadir un índice de las figuras generadas (threshold_analysis.png, pr_curve.png, confusion_matrix.png) con una línea de descripción cada una
      Criterio: `README.md` no tiene líneas truncadas ni enlaces rotos; verificar con `python -c "import re,os,sys; ..."` o revisando que cada ruta enlazada existe en `results/figuras/`
- [ ] Añadir `scripts/verify_results.py` que ejecute `run_pipeline.py` en modo verificación y compruebe que `results/metrics.json` contiene las 4 variantes con las claves precision/recall/f1/roc_auc/auc_pr y que cada figura listada existe y pesa >0 bytes
      Criterio: `venv\Scripts\python scripts/verify_results.py` imprime `OK` y sale con código 0; falla con código 1 si falta una clave o figura
- [ ] Crear `AGENTS.md` en la raíz del repo (stack, comandos de ejecución, dónde viven datos/resultados, reglas de no commitear `data/creditcard.csv`) y enlazarlo desde `CLAUDE.md`
      Criterio: Existen `AGENTS.md` y `CLAUDE.md`; `CLAUDE.md` contiene la referencia a `AGENTS.md` y `openspec/project.md` deja de apuntar a un archivo inexistente
- [ ] Fijar el repositorio en el perfil de GitHub (pinned repositories) y comprobar que la descripción y los topics (`fraud-detection`, `machine-learning`, `xgboost`, `imbalanced-data`) están puestos
      Criterio: La página principal del perfil muestra `fraud-detection-pipeline` entre los repos fijados y el repo tiene los topics indicados
- [ ] Añadir al CV una entrada de proyecto 'Pipeline de detección de fraude' con 2 bullets (desbalance 0.17%, AUC-PR 0.838 con XGBoost + scale_pos_weight) y enlace al repo
      Criterio: El archivo del CV (`.md`/`.pdf` versionado) contiene la URL del repo y los dos bullets; verificado con una búsqueda del texto en el archivo
