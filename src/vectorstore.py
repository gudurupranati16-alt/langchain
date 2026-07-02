import os
import pickle
import zlib
import requests
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereEmbeddings
from data_loader import load_product_documents, split_documents

# ── Config ────────────────────────────────────────────────────────────────────

SUPABASE_URL  = os.getenv("SUPABASE_URL")
SUPABASE_KEY  = os.getenv("SUPABASE_SERVICE_KEY")
BUCKET_NAME   = os.getenv("SUPABASE_BUCKET", "shopbot-index")
INDEX_OBJECT  = "faiss_index.pkl"

# ── Singletons ────────────────────────────────────────────────────────────────

_embeddings  = None
_vectorstore = None


def get_embeddings() -> CohereEmbeddings:
    global _embeddings
    if _embeddings is None:
        print("[VectorStore] Loading Cohere embeddings...")
        _embeddings = CohereEmbeddings(
            model="embed-english-v3.0",
            cohere_api_key=os.getenv("COHERE_API_KEY"),
        )
        print("[VectorStore] Cohere embeddings ready.")
    return _embeddings


# ── Supabase Storage helpers ──────────────────────────────────────────────────

def _supabase_headers() -> dict:
    return {
        "apikey":        SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
    }


def _upload_index(data: bytes):
    url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{INDEX_OBJECT}"
    headers = {
        **_supabase_headers(),
        "Content-Type": "application/octet-stream",
        "x-upsert":     "true",
    }
    resp = requests.post(url, headers=headers, data=data, timeout=60)
    resp.raise_for_status()
    print(f"[VectorStore] Index uploaded to Supabase ({len(data)} bytes).")


def _download_index() -> bytes | None:
    url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{INDEX_OBJECT}"
    resp = requests.get(url, headers=_supabase_headers(), timeout=60)
    if resp.status_code == 404:
        print("[VectorStore] No existing index found in Supabase.")
        return None
    resp.raise_for_status()
    print(f"[VectorStore] Index downloaded from Supabase ({len(resp.content)} bytes).")
    return resp.content


def _serialise(vs: FAISS) -> bytes:
    """Save FAISS index to a temp dir, zip it, return bytes."""
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    try:
        vs.save_local(tmp)
        zip_path = shutil.make_archive(tmp + "_archive", "zip", tmp)
        with open(zip_path, "rb") as f:
            data = f.read()
        compressed = zlib.compress(data, level=6)
        print(f"[VectorStore] Serialised ({len(compressed)} bytes compressed).")
        return compressed
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _deserialise(data: bytes, embeddings) -> FAISS:
    """Decompress, unzip, load FAISS index from bytes."""
    import tempfile, shutil, zipfile
    tmp = tempfile.mkdtemp()
    try:
        zip_path = tmp + "_archive.zip"
        with open(zip_path, "wb") as f:
            f.write(zlib.decompress(data))
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(tmp)
        vs = FAISS.load_local(tmp, embeddings, allow_dangerous_deserialization=True)
        return vs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── Public API ────────────────────────────────────────────────────────────────

def build_vectorstore(force_rebuild: bool = False) -> FAISS:
    global _vectorstore
    embeddings = get_embeddings()

    if not force_rebuild:
        raw = _download_index()
        if raw:
            try:
                _vectorstore = _deserialise(raw, embeddings)
                print("[VectorStore] Index loaded from Supabase.")
                return _vectorstore
            except Exception as e:
                print(f"[VectorStore] Failed to deserialise index: {e}. Rebuilding...")

    print("[VectorStore] Building new FAISS index from API data...")
    docs   = load_product_documents()
    chunks = split_documents(docs)
    _vectorstore = FAISS.from_documents(chunks, embeddings)

    try:
        data = _serialise(_vectorstore)
        _upload_index(data)
    except Exception as e:
        print(f"[VectorStore] Upload failed: {e}")
        raise

    return _vectorstore


def get_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is None:
        build_vectorstore()
    return _vectorstore


def rebuild_vectorstore() -> FAISS:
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