import os
import uuid
import requests
import pandas as pd
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ── In-memory cache (replaced on each refresh) ────────────────────────────────
_df_cache: pd.DataFrame | None = None

FAKESTORE_URL = "https://fakestoreapi.com/products"


# ── Fetch & normalise ─────────────────────────────────────────────────────────

def fetch_products_from_api() -> pd.DataFrame:
    """
    Pull products from FakeStore API and normalise into the
    column schema the rest of the app expects.
    """
    print("[DataLoader] Fetching products from FakeStore API...")
    resp = requests.get(FAKESTORE_URL, timeout=10)
    resp.raise_for_status()
    raw = resp.json()  # list of dicts

    rows = []
    for item in raw:
        rating = item.get("rating", {})
        rows.append({
            "product_id":          str(item.get("id", uuid.uuid4())),
            "product_name":        item.get("title", "N/A"),
            "category":            item.get("category", "N/A").title(),
            "subcategory":         "N/A",
            "brand":               "N/A",          # FakeStore has no brand field
            "price":               item.get("price", 0.0),
            "rating_avg":          rating.get("rate", 0.0),
            "review_count":        rating.get("count", 0),
            "stock_quantity":      100,             # FakeStore has no stock field
            "product_description": item.get("description", "N/A"),
        })

    df = pd.DataFrame(rows).fillna("N/A")
    print(f"[DataLoader] Fetched {len(df)} products.")
    return df


# ── Public accessors ──────────────────────────────────────────────────────────

def get_product_df() -> pd.DataFrame:
    """Return cached DataFrame, fetching from API if not yet loaded."""
    global _df_cache
    if _df_cache is None:
        _df_cache = fetch_products_from_api()
    return _df_cache


def refresh_product_df() -> pd.DataFrame:
    """Force a fresh fetch from the API, replacing the cache."""
    global _df_cache
    _df_cache = fetch_products_from_api()
    return _df_cache


def invalidate_cache():
    """Clear the in-memory cache (call before rebuilding vectorstore)."""
    global _df_cache
    _df_cache = None


# ── Document builders ─────────────────────────────────────────────────────────

def load_product_documents() -> list[Document]:
    df = get_product_df()
    documents = []
    for _, row in df.iterrows():
        content = f"""
Product Name: {row.get('product_name', 'N/A')}
Category: {row.get('category', 'N/A')}
Subcategory: {row.get('subcategory', 'N/A')}
Brand: {row.get('brand', 'N/A')}
Price: ${row.get('price', 'N/A')}
Rating: {row.get('rating_avg', 'N/A')} / 5
Reviews: {row.get('review_count', 'N/A')}
Stock: {row.get('stock_quantity', 'N/A')}
Description: {row.get('product_description', 'N/A')}
""".strip()

        metadata = {
            "product_id":  str(row.get("product_id", "")),
            "name":        str(row.get("product_name", "")),
            "category":    str(row.get("category", "")),
            "subcategory": str(row.get("subcategory", "")),
            "brand":       str(row.get("brand", "")),
            "price":       str(row.get("price", "")),
            "rating":      str(row.get("rating_avg", "")),
            "reviews":     str(row.get("review_count", "")),
            "stock":       str(row.get("stock_quantity", "")),
            "description": str(row.get("product_description", "")),
        }
        documents.append(Document(page_content=content, metadata=metadata))

    print(f"[DataLoader] Built {len(documents)} product documents.")
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[DataLoader] Split into {len(chunks)} chunks.")
    return chunks