import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import pandas as pd
from src.predict import predict_delivery_prob
from src.recommend import DATA_PATH, get_top_products

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "template"

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/products": ("products.html", "text/html; charset=utf-8"),
    "/product": ("product.html", "text/html; charset=utf-8"),
    "/checkout": ("checkout.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def get_product_detail(product_id: int) -> dict:
    products = pd.read_excel(DATA_PATH, sheet_name="products")
    reviews = pd.read_excel(DATA_PATH, sheet_name="reviews")

    match = products[products["product_id"] == product_id]
    if match.empty:
        return {"product": None, "reviews": []}

    prod_reviews = reviews[reviews["product_id"] == product_id]
    avg_rating = round(float(prod_reviews["rating"].mean()), 2) if not prod_reviews.empty else 0.0
    review_count = int(len(prod_reviews))

    row = match.iloc[0].to_dict()
    row["avg_rating"] = avg_rating
    row["review_count"] = review_count

    review_list = []
    for _, r in prod_reviews.iterrows():
        review_list.append({
            "rating": r.get("rating"),
            "review_text": r.get("review_text", ""),
        })

    return {"product": row, "reviews": review_list}

class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path in STATIC_FILES:
            filename, content_type = STATIC_FILES[parsed.path]
            file_path = TEMPLATE_DIR / filename
            if not file_path.exists():
                self.send_response(404)
                self.end_headers()
                return
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return


        if parsed.path == "/recommend":
            qs = parse_qs(parsed.query)
            category = qs.get("category", [None])[0]
            top_n = int(qs.get("top_n", ["5"])[0])
            items = get_top_products(category=category, top_n=top_n)
            self._send_json({"recommendations": items})
            return

        if parsed.path == "/api/product":
            qs = parse_qs(parsed.query)
            try:
                pid = int(qs.get("id", ["0"])[0])
            except ValueError:
                pid = 0
            self._send_json(get_product_detail(pid))
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/predict":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) or b"{}"
        payload = json.loads(raw)
        prob = predict_delivery_prob(payload)
        self._send_json({"delivery_probability": round(prob, 4)})

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Serving on http://0.0.0.0:{port}")
    server.serve_forever()
