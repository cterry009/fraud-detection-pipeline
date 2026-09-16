"""Estrategias de manejo de desbalance de clases."""
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_class_weight


def apply_smote(X_train, y_train, random_state=42):
    """Aplica SMOTE SOLO sobre el conjunto de entrenamiento."""
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, y_res


def compute_class_weights(y_train):
    """Devuelve dict {clase: peso} balanceado."""
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(zip(classes, weights))


def compute_scale_pos_weight(y_train):
    """Para XGBoost: ratio negativos/positivos, usado como scale_pos_weight."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    return n_neg / max(n_pos, 1)
