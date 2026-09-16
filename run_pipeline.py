"""Pipeline completo: genera datos si hace falta, entrena 4 variantes
(RandomForest/XGBoost x SMOTE/class_weight), evalúa y guarda resultados en
results/ (métricas en metrics.json, figuras en results/figuras/)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from data.generate_synthetic import generate_synthetic_creditcard
from src.data_processing import report_class_imbalance, split_data, scale_features
from src.resampling import apply_smote, compute_scale_pos_weight
from src.model import train_random_forest, train_xgboost, predict_proba
from src.evaluate import (
    compute_metrics,
    plot_precision_recall_curve,
    plot_confusion_matrix,
    threshold_analysis,
)

DATA_PATH = "data/creditcard.csv"
FIG_DIR = "results/figuras"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        df = generate_synthetic_creditcard()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)

    report_class_imbalance(df)

    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test, _ = scale_features(X_train, X_test)

    X_sm, y_sm = apply_smote(X_train, y_train)
    spw = compute_scale_pos_weight(y_train)

    models = {
        "RF_SMOTE": train_random_forest(X_sm, y_sm, class_weight=None),
        "RF_class_weight": train_random_forest(X_train, y_train, class_weight="balanced"),
        "XGB_SMOTE": train_xgboost(X_sm, y_sm, scale_pos_weight=1.0),
        "XGB_scale_pos_weight": train_xgboost(X_train, y_train, scale_pos_weight=spw),
    }

    results = {}
    probas = {}
    for name, model in models.items():
        proba = predict_proba(model, X_test)
        probas[name] = proba
        results[name] = compute_metrics(y_test, proba)
        plot_precision_recall_curve(
            y_test, proba, f"{name} — Precision-Recall", f"{FIG_DIR}/pr_{name.lower()}.png"
        )

    best_name = max(results, key=lambda k: results[k]["auc_pr"])
    best_proba = probas[best_name]

    plot_confusion_matrix(
        y_test, best_proba, 0.5,
        f"Matriz de confusión — {best_name} (threshold=0.5)",
        f"{FIG_DIR}/confusion_best.png",
    )
    threshold_analysis(
        y_test, best_proba, f"Threshold analysis — {best_name}", f"{FIG_DIR}/threshold_analysis.png"
    )

    summary = {"variants": results, "best": best_name, "scale_pos_weight_used": spw}
    with open("results/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
