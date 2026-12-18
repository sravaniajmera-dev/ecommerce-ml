from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "Data" / "synthetic_ecommerce_dataset_multisheet.xlsx"

def get_top_products(category: str | None = None, top_n: int = 5, data_path: Path = DATA_PATH) -> list[dict]:
    products = pd.read_excel(data_path, sheet_name="products")
    reviews = pd.read_excel(data_path, sheet_name="reviews")

    stats = (
        reviews.groupby("product_id", as_index=False)
        .agg(avg_rating=("rating", "mean"), review_count=("rating", "count"))
    )
    merged = products.merge(stats, on="product_id", how="left")
    merged["avg_rating"] = merged["avg_rating"].fillna(0.0).round(2)
    merged["review_count"] = merged["review_count"].fillna(0).astype(int)
    merged = merged[merged["stock"] > 0]

    if category:
        merged = merged[merged["category"].astype(str).str.lower() == category.strip().lower()]

    ranked = merged.sort_values(by=["avg_rating", "review_count"], ascending=[False, False]).head(top_n)
    return ranked[["product_id", "product_name", "category", "price", "stock", "avg_rating", "review_count"]].to_dict(orient="records")

if __name__ == "__main__":
    for row in get_top_products(top_n=5):
        print(row)
