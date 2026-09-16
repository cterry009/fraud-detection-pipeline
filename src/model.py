"""Modelos de clasificación para detección de fraude."""
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_random_forest(X_train, y_train, class_weight=None, random_state=42):
    """Entrena un RandomForest. class_weight='balanced' es la alternativa a SMOTE."""
    model = RandomForestClassifier(
        n_estimators=200, random_state=random_state, class_weight=class_weight, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, scale_pos_weight=1.0, random_state=42):
    """Entrena un XGBClassifier con scale_pos_weight calculado para el desbalance."""
    model = XGBClassifier(
        random_state=random_state,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        n_estimators=200,
    )
    model.fit(X_train, y_train)
    return model


def predict_proba(model, X):
    """Probabilidad de la clase positiva (fraude)."""
    return model.predict_proba(X)[:, 1]
