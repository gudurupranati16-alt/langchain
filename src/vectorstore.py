import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from data_loader import load_product_documents, split_documents

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/products.csv")
INDEX_PATH = os.path.join(BASE_DIR, "../faiss_index")

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Singleton — loaded once, reused forever
_embeddings = None


def get_embeddings():
    """Load HuggingFace embedding model once and cache it globally."""
    global _embeddings
    if _embeddings is None:
        print("[VectorStore] Loading embedding model...")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("[VectorStore] Embedding model ready.")
    return _embeddings


def build_vectorstore(force_rebuild: bool = False) -> FAISS:
    """
    Build FAISS index from product CSV.
    If index already exists on disk, load it (skip re-embedding).
    Set force_rebuild=True to re-embed from scratch.
    """
    embeddings = get_embeddings()

    # Load from disk if exists and not forcing rebuild
    if os.path.exists(INDEX_PATH) and not force_rebuild:
        print(f"[VectorStore] Loading existing index from {INDEX_PATH}")
        vectorstore = FAISS.load_local(
            INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True  # safe — our own files
        )
        print("[VectorStore] Index loaded successfully.")
        return vectorstore

    # Build fresh index
    print("[VectorStore] Building new FAISS index...")
    docs = load_product_documents(DATA_PATH)
    chunks = split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to disk so next startup is instant
    os.makedirs(INDEX_PATH, exist_ok=True)
    vectorstore.save_local(INDEX_PATH)
    print(f"[VectorStore] Index saved to {INDEX_PATH}")

    return vectorstore


def get_retriever(vectorstore: FAISS, k: int = 4):
    """
    Return a retriever that fetches top-k most similar product chunks.
    MMR (Maximal Marginal Relevance) reduces duplicate results.
    """
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": k * 3,
            "lambda_mult": 0.7,
        }
    )
    print(f"[VectorStore] Retriever ready (MMR, k={k})")
    return retriever


if __name__ == "__main__":
    vs = build_vectorstore(force_rebuild=True)
    retriever = get_retriever(vs)

    test_query = "affordable running shoes under $150"
    print(f"\n--- Test Query: '{test_query}' ---")
    results = retriever.invoke(test_query)

    for i, doc in enumerate(results):
        print(f"\n[Result {i+1}]")
        print(doc.page_content)
        print("Metadata:", doc.metadata)