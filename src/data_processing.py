"""Carga y preprocesamiento de datos para el pipeline de detección de fraude."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path="data/creditcard.csv"):
    """Carga el CSV de transacciones. Columnas esperadas: Time, V1-V28, Amount, Class."""
    return pd.read_csv(path)


def report_class_imbalance(df, target_col="Class"):
    """Imprime y devuelve el conteo/porcentaje de cada clase."""
    counts = df[target_col].value_counts()
    pct = df[target_col].value_counts(normalize=True) * 100
    print("Conteo de clases:")
    print(counts)
    print("\nPorcentaje de clases:")
    print(pct.round(4))
    return counts, pct


def split_data(df, target_col="Class", test_size=0.2, random_state=42):
    """Split estratificado (crítico dado el desbalance)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def scale_features(X_train, X_test, cols=("Amount", "Time")):
    """Escala solo Amount y Time (V1-V28 ya vienen normalizadas por el PCA original)."""
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    cols = [c for c in cols if c in X_train.columns]
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])
    return X_train, X_test, scaler
