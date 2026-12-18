from pathlib import Path
import joblib
import numpy as np
from src.preprocess import load_and_merge_data, prepare_features
MODEL_PATH = Path("model/delivery_model.joblib")
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
def train_model(lr=0.05, epochs=800, test_ratio=0.2, seed=42):
    df = load_and_merge_data()
    X_df, y_series = prepare_features(df, target_col="delivered")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_df))
    split = int(len(X_df) * (1 - test_ratio))
    tr, te = idx[:split], idx[split:]
    X_tr, y_tr = X_df.iloc[tr].to_numpy(dtype=float), y_series.iloc[tr].to_numpy(dtype=float)
    X_te, y_te = X_df.iloc[te].to_numpy(dtype=float), y_series.iloc[te].to_numpy(dtype=float)
    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) == 0, 1.0, X_tr.std(axis=0))
    X_tr_s, X_te_s = (X_tr - mean) / std, (X_te - mean) / std
    w, b = np.zeros(X_tr_s.shape[1], dtype=float), 0.0
    for _ in range(epochs):
        err = sigmoid(X_tr_s @ w + b) - y_tr
        w -= lr * ((X_tr_s.T @ err) / len(y_tr))
        b -= lr * float(np.mean(err))
    acc = float(np.mean((sigmoid(X_te_s @ w + b) >= 0.5).astype(float) == y_te))
    art = {"weights": w, "bias": b, "mean": mean, "std": std, "feature_columns": list(X_df.columns), "test_accuracy": acc}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, MODEL_PATH)
    return art
if __name__ == "__main__":
    r = train_model()
    print("Saved to", MODEL_PATH, "| Test accuracy:", round(r["test_accuracy"], 4))
