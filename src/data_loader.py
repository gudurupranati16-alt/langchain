import pandas as pd
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

_df_cache = None

def get_product_df(csv_path: str) -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        print(f"[DataLoader] Reading CSV from {csv_path}...")
        _df_cache = pd.read_csv(csv_path)
        _df_cache = _df_cache.fillna("N/A")
    return _df_cache

def load_product_documents(csv_path: str) -> list[Document]:
    df = get_product_df(csv_path)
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
            "product_id": str(row.get("product_id", "")),
            "name":       str(row.get("product_name", "")),
            "category":   str(row.get("category", "")),
            "subcategory":str(row.get("subcategory", "")),
            "brand":      str(row.get("brand", "")),
            "price":      str(row.get("price", "")),
            "rating":     str(row.get("rating_avg", "")),
            "reviews":    str(row.get("review_count", "")),
            "stock":      str(row.get("stock_quantity", "")),
            "description":str(row.get("product_description", "")),
        }
        documents.append(Document(page_content=content, metadata=metadata))

    print(f"[DataLoader] Loaded {len(documents)} product documents")
    return documents

def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"[DataLoader] Split into {len(chunks)} chunks")
    return chunks

if __name__ == "__main__":
    csv_path = os.path.join(os.path.dirname(__file__), "../data/products.csv")
    docs = load_product_documents(csv_path)
    chunks = split_documents(docs)
    print("\n--- Sample Chunk ---")
    print(chunks[0].page_content)
    print("Metadata:", chunks[0].metadata)