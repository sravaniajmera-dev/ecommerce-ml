from pathlib import Path
import joblib
import numpy as np
import pandas as pd
MODEL_PATH = Path("model/delivery_model.joblib")
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
def predict_delivery_prob(order: dict, model_path: Path = MODEL_PATH) -> float:
    art = joblib.load(model_path)
    df = pd.DataFrame([order])
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    cols = ["order_value", "age", "loyalty_score", "order_month", "order_dayofweek", "product_category", "payment_method", "gender", "city"]
    X_raw = pd.get_dummies(df[cols], drop_first=False, dtype=float)
    X_aligned = X_raw.reindex(columns=art["feature_columns"], fill_value=0.0).to_numpy(dtype=float)
    X_scaled = (X_aligned - art["mean"]) / art["std"]
    prob = float(sigmoid(X_scaled @ art["weights"] + art["bias"])[0])
    return prob
