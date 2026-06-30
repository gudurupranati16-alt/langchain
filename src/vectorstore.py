import os
import pickle
import requests
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from data_loader import load_product_documents, split_documents

# ── Config ────────────────────────────────────────────────────────────────────

SUPABASE_URL  = os.getenv("SUPABASE_URL")
SUPABASE_KEY  = os.getenv("SUPABASE_SERVICE_KEY")
BUCKET_NAME   = os.getenv("SUPABASE_BUCKET", "shopbot-index")
INDEX_OBJECT  = "faiss_index.pkl"

# ── Singletons ────────────────────────────────────────────────────────────────

_embeddings  = None
_vectorstore = None


def get_embeddings() -> OpenAIEmbeddings:
    global _embeddings
    if _embeddings is None:
        print("[VectorStore] Loading OpenAI embeddings...")
        _embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        print("[VectorStore] OpenAI embeddings ready.")
    return _embeddings


# ── Supabase Storage helpers ──────────────────────────────────────────────────

def _supabase_headers() -> dict:
    return {
        "apikey":        SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
    }


def _upload_index(data: bytes):
    """Upload serialised FAISS index bytes to Supabase Storage."""
    url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{INDEX_OBJECT}"
    headers = {
        **_supabase_headers(),
        "Content-Type": "application/octet-stream",
        "x-upsert":     "true",   # overwrite if exists
    }
    resp = requests.post(url, headers=headers, data=data, timeout=60)
    resp.raise_for_status()
    print(f"[VectorStore] Index uploaded to Supabase ({len(data)} bytes).")


def _download_index() -> bytes | None:
    """Download FAISS index bytes from Supabase Storage. Returns None if not found."""
    url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{INDEX_OBJECT}"
    resp = requests.get(url, headers=_supabase_headers(), timeout=60)
    if resp.status_code == 404:
        print("[VectorStore] No existing index found in Supabase.")
        return None
    resp.raise_for_status()
    print(f"[VectorStore] Index downloaded from Supabase ({len(resp.content)} bytes).")
    return resp.content


def _serialise(vs: FAISS) -> bytes:
    """Pickle FAISS vectorstore to bytes."""
    return pickle.dumps(vs)


def _deserialise(data: bytes) -> FAISS:
    """Unpickle FAISS vectorstore from bytes."""
    return pickle.loads(data)   # noqa: S301 — our own serialised data


# ── Public API ────────────────────────────────────────────────────────────────

def build_vectorstore(force_rebuild: bool = False) -> FAISS:
    """
    Load FAISS index from Supabase Storage if available,
    otherwise build fresh from FakeStore API data and upload.
    force_rebuild=True always rebuilds and re-uploads.
    """
    global _vectorstore
    embeddings = get_embeddings()

    if not force_rebuild:
        raw = _download_index()
        if raw:
            try:
                _vectorstore = _deserialise(raw)
                print("[VectorStore] Index loaded from Supabase.")
                return _vectorstore
            except Exception as e:
                print(f"[VectorStore] Failed to deserialise index: {e}. Rebuilding...")

    # Build fresh
    print("[VectorStore] Building new FAISS index from API data...")
    docs   = load_product_documents()
    chunks = split_documents(docs)
    _vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to Supabase
    try:
        _upload_index(_serialise(_vectorstore))
    except Exception as e:
        print(f"[VectorStore] Warning: could not upload index to Supabase: {e}")

    return _vectorstore

def get_vectorstore() -> FAISS | None:
    global _vectorstore
    if _vectorstore is None:
        try:
            build_vectorstore()
        except Exception as e:
            print(f"[VectorStore] Warning: could not load index on startup: {e}")
    return _vectorstore

def rebuild_vectorstore() -> FAISS:
    """Force a fresh build — called by /api/refresh."""
    return build_vectorstore(force_rebuild=True)


def get_retriever(vectorstore: FAISS, k: int = 4):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":           k,
            "fetch_k":     k * 3,
            "lambda_mult": 0.7,
        },
    )
    print(f"[VectorStore] Retriever ready (MMR, k={k})")
    return retriever