"""Evaluación del pipeline de detección de fraude."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_proba, threshold=0.5):
    """Métricas estándar + AUC-PR (average_precision_score), la métrica correcta
    bajo desbalance severo, más informativa que ROC-AUC aquí."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "auc_pr": float(average_precision_score(y_true, y_proba)),
    }


def plot_precision_recall_curve(y_true, y_proba, title, path):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AUC-PR = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_confusion_matrix(y_true, y_proba, threshold, title, path):
    """Matriz de confusión anotada con el significado de cada celda en
    términos de negocio (falso negativo = fraude no detectado = costo alto)."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    labels = [
        ["VN: normal correcto", "FP: alerta falsa"],
        ["FN: fraude NO detectado (costo alto)", "VP: fraude detectado"],
    ]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{labels[i][j]}", ha="center", va="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred: Normal", "Pred: Fraude"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Real: Normal", "Real: Fraude"])
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def threshold_analysis(y_true, y_proba, title, path):
    """Precision/recall en función del threshold, para justificar el punto de
    corte final en vez de usar 0.5 sin justificación."""
    thresholds = np.arange(0.1, 0.9, 0.05)
    precisions, recalls = [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, precisions, label="Precision", marker="o")
    plt.plot(thresholds, recalls, label="Recall", marker="s")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return thresholds, precisions, recalls
