# Dataset

Este proyecto está diseñado para el dataset real **"Credit Card Fraud Detection"**
de Kaggle (`mlg-ulb/creditcardfraud`): 284,807 transacciones, ~0.17% fraude,
variables `V1`-`V28` anonimizadas por PCA, más `Time` y `Amount`.

**En este repo se usa un dataset SINTÉTICO** (`generate_synthetic.py`) que
imita esa misma estructura y ese mismo nivel de desbalance, porque descargar
el dataset real requiere una cuenta y API key de Kaggle que no estaba
disponible al construir este proyecto. El pipeline completo (resampling,
modelos, evaluación, análisis de umbral) es igual de válido sobre el
sintético — solo cambian los números finales.

## Para usar el dataset real

1. Crea una cuenta en kaggle.com y una API key (`~/.kaggle/kaggle.json`).
2. Descarga: `kaggle datasets download -d mlg-ulb/creditcardfraud`
3. Descomprime y coloca `creditcard.csv` en esta carpeta (`data/creditcard.csv`).
4. Corre `python run_pipeline.py` normalmente — usará ese CSV en vez de
   generar el sintético (el pipeline solo genera datos sintéticos si
   `data/creditcard.csv` no existe).
