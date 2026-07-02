import os
import uuid
import base64
import requests
import pandas as pd
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ── In-memory cache ───────────────────────────────────────────────────────────
_df_cache: pd.DataFrame | None = None

# ── eBay API Config ───────────────────────────────────────────────────────────
EBAY_CLIENT_ID     = os.getenv("EBAY_CLIENT_ID")
EBAY_CLIENT_SECRET = os.getenv("EBAY_CLIENT_SECRET")
EBAY_TOKEN_URL     = "https://api.ebay.com/identity/v1/oauth2/token"
EBAY_BROWSE_URL    = "https://api.ebay.com/buy/browse/v1/item_summary/search"

# Categories to fetch (eBay category IDs)
EBAY_SEARCHES = [
    "laptop", "smartphone", "running shoes", "headphones", "watch",
    "backpack", "camera", "gaming console", "sunglasses", "perfume",
    "tablet", "keyboard", "mouse", "monitor", "printer",
    "earbuds", "smartwatch", "jacket", "sneakers", "handbag",
    "yoga mat", "dumbbells", "bicycle", "coffee maker", "air purifier",
]

def _get_ebay_token() -> str:
    """Get eBay OAuth application token."""
    credentials = base64.b64encode(
        f"{EBAY_CLIENT_ID}:{EBAY_CLIENT_SECRET}".encode()
    ).decode()
    
    resp = requests.post(
        EBAY_TOKEN_URL,
        headers={
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data="grant_type=client_credentials&scope=https://api.ebay.com/oauth/api_scope",
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_products_from_api() -> pd.DataFrame:
    """Fetch products from eBay Browse API across multiple search terms."""
    print("[DataLoader] Fetching products from eBay API...")
    
    token = _get_ebay_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
        "Content-Type": "application/json",
    }
    
    rows = []
    seen_ids = set()
    
    for search_term in EBAY_SEARCHES:
        try:
            resp = requests.get(
                EBAY_BROWSE_URL,
                headers=headers,
                params={
                    "q": search_term,
                    "limit": 20,
                    "filter": "buyingOptions:{FIXED_PRICE}",
                },
                timeout=10,
            )
            resp.raise_for_status()
            items = resp.json().get("itemSummaries", [])
            
            for item in items:
                item_id = item.get("itemId", "")
                if item_id in seen_ids:
                    continue
                seen_ids.add(item_id)
                
                price = item.get("price", {}).get("value", "0")
                image = item.get("image", {}).get("imageUrl", "")
                condition = item.get("condition", "N/A")
                seller = item.get("seller", {}).get("username", "N/A")
                rating = item.get("feedbackScore", 0)
                category = item.get("categories", [{}])[0].get("categoryName", search_term.title())
                
                rows.append({
                    "product_id":          str(item_id),
                    "product_name":        item.get("title", "N/A"),
                    "category":            category,
                    "subcategory":         search_term.title(),
                    "brand":               seller,
                    "price":               float(price),
                    "rating_avg":          min(5.0, round(float(rating) / 20, 1)) if rating else 0.0,
                    "review_count":        0,
                    "stock_quantity":      99,
                    "product_description": f"{condition} condition. {item.get('title', '')}. Available on eBay.",
                    "image_url":           image,
                })
        except Exception as e:
            print(f"[DataLoader] Warning: failed to fetch '{search_term}': {e}")
            continue
    
    df = pd.DataFrame(rows).fillna("N/A")
    print(f"[DataLoader] Fetched {len(df)} products from eBay.")
    return df


# ── Public accessors ──────────────────────────────────────────────────────────

def get_product_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = fetch_products_from_api()
    return _df_cache


def refresh_product_df() -> pd.DataFrame:
    global _df_cache
    _df_cache = fetch_products_from_api()
    return _df_cache


def invalidate_cache():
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
Brand/Seller: {row.get('brand', 'N/A')}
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