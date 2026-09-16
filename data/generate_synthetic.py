"""Genera un dataset sintético que imita la estructura del dataset real de
Kaggle 'Credit Card Fraud Detection' (mlg-ulb/creditcardfraud): mismas
columnas (Time, V1-V28, Amount, Class) y el mismo desbalance severo (~0.17%
de fraude). Ver README.md en esta carpeta para más contexto.
"""
import numpy as np
import pandas as pd


def generate_synthetic_creditcard(n_samples=80000, fraud_rate=0.0017, seed=42):
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_samples * fraud_rate), 20)
    n_normal = n_samples - n_fraud

    n_v = 28
    cov = np.eye(n_v)
    normal_v = rng.multivariate_normal(mean=np.zeros(n_v), cov=cov, size=n_normal)

    # Las filas de fraude se desplazan levemente en un subconjunto de
    # variables V, con bastante solapamiento con la clase normal (como
    # ocurre en el dataset real: separable pero lejos de ser trivial).
    fraud_mean = np.zeros(n_v)
    shifted_idx = rng.choice(n_v, size=6, replace=False)
    fraud_mean[shifted_idx] = rng.uniform(1.3, 2.4, size=6) * rng.choice([-1, 1], size=6)
    fraud_cov = cov * 1.3  # algo de varianza intra-clase extra = solapamiento parcial
    fraud_v = rng.multivariate_normal(mean=fraud_mean, cov=fraud_cov, size=n_fraud)

    normal_amount = rng.lognormal(mean=3.0, sigma=1.2, size=n_normal)
    fraud_amount = rng.lognormal(mean=3.6, sigma=1.6, size=n_fraud)

    time_span = 172800  # 48 horas en segundos, como el dataset real
    normal_time = rng.uniform(0, time_span, size=n_normal)
    fraud_time = rng.uniform(0, time_span, size=n_fraud)

    df_normal = pd.DataFrame(normal_v, columns=[f"V{i + 1}" for i in range(n_v)])
    df_normal["Time"] = normal_time
    df_normal["Amount"] = normal_amount
    df_normal["Class"] = 0

    df_fraud = pd.DataFrame(fraud_v, columns=[f"V{i + 1}" for i in range(n_v)])
    df_fraud["Time"] = fraud_time
    df_fraud["Amount"] = fraud_amount
    df_fraud["Class"] = 1

    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    cols = ["Time"] + [f"V{i + 1}" for i in range(n_v)] + ["Amount", "Class"]
    return df[cols]


if __name__ == "__main__":
    out = generate_synthetic_creditcard()
    out.to_csv("data/creditcard.csv", index=False)
    print(f"Generado data/creditcard.csv con {len(out)} filas, {int(out['Class'].sum())} fraudes.")
