from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/synthetic_ecommerce_dataset_multisheet.xlsx")


def load_and_merge_data(excel_path: Path = DATA_PATH) -> pd.DataFrame:
    orders = pd.read_excel(excel_path, sheet_name="orders")
    customers = pd.read_excel(excel_path, sheet_name="customers")
    merged = orders.merge(customers, on="customer_id", how="left")
    return merged


def prepare_features(df: pd.DataFrame, target_col: str = "delivered") -> tuple[pd.DataFrame, pd.Series]:
    data = df.copy()
    data["order_date"] = pd.to_datetime(data["order_date"])
    data["order_month"] = data["order_date"].dt.month
    data["order_dayofweek"] = data["order_date"].dt.dayofweek

    y = data[target_col]
    feature_cols = [
        "order_value",
        "age",
        "loyalty_score",
        "order_month",
        "order_dayofweek",
        "product_category",
        "payment_method",
        "gender",
        "city",
    ]
    X = pd.get_dummies(data[feature_cols], drop_first=False, dtype=float)
    return X, y
