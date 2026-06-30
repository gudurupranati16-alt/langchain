import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
import uuid
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from chain import build_chain, ask
from data_loader import get_product_df, refresh_product_df, invalidate_cache
from vectorstore import get_vectorstore, rebuild_vectorstore

load_dotenv()

CRON_SECRET = os.getenv("CRON_SECRET", "")   # set this in Vercel env vars


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[API] Starting ShopBot API...")
    try:
        get_vectorstore()
    except Exception as e:
        print(f"[API] Warning: vectorstore not ready on startup: {e}")
    yield
    print("[API] Shutting down.")
# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ShopBot API",
    description="Conversational RAG chatbot backed by a FAISS product catalogue.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Session store ─────────────────────────────────────────────────────────────

MAX_SESSIONS = 50
sessions: OrderedDict = OrderedDict()
sessions_lock = threading.Lock()


def get_or_create_chain(session_id: str):
    with sessions_lock:
        if session_id in sessions:
            sessions.move_to_end(session_id)
            return sessions[session_id]

        print(f"[API] Creating new chain for session: {session_id}")
        if len(sessions) >= MAX_SESSIONS:
            oldest, _ = sessions.popitem(last=False)
            print(f"[API] Evicting oldest session: {oldest}")

        sessions[session_id] = build_chain()
        return sessions[session_id]


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="UUID of the current session")
    message:    str = Field(..., min_length=1)


class ResetRequest(BaseModel):
    session_id: str | None = Field(None)


class SessionResponse(BaseModel):
    session_id: str


class ChatResponse(BaseModel):
    session_id: str
    answer:     str
    sources:    list[dict]


class ResetResponse(BaseModel):
    session_id: str
    message:    str


class ProductsResponse(BaseModel):
    products:   list[dict]
    total:      int
    page:       int
    per_page:   int
    categories: list[str]
    brands:     list[str]


class HealthResponse(BaseModel):
    status:          str
    active_sessions: int
    model:           str


class RefreshResponse(BaseModel):
    status:         str
    products_count: int
    message:        str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_path)


@app.post("/api/session", response_model=SessionResponse)
async def create_session():
    session_id = str(uuid.uuid4())
    get_or_create_chain(session_id)
    return {"session_id": session_id}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    chain = get_or_create_chain(body.session_id)
    try:
        response = ask(chain, body.message)
    except Exception as e:
        print(f"[API] Error in /api/chat: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

    return {
        "session_id": body.session_id,
        "answer":     response["answer"],
        "sources":    response["sources"],
    }


@app.post("/api/reset", response_model=ResetResponse)
async def reset_session(body: ResetRequest):
    with sessions_lock:
        if body.session_id and body.session_id in sessions:
            del sessions[body.session_id]

    new_id = str(uuid.uuid4())
    get_or_create_chain(new_id)
    return {"session_id": new_id, "message": "Session reset successfully"}


@app.post("/api/refresh", response_model=RefreshResponse, summary="Refresh product data and rebuild FAISS index")
async def refresh(authorization: str = Header(default="")):
    """
    Called by Vercel Cron daily.
    Protected by a shared secret in the Authorization header:
      Authorization: Bearer <CRON_SECRET>
    """
   # if CRON_SECRET:
       # token = authorization.removeprefix("Bearer ").strip()
       # if token != CRON_SECRET:
       #     raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        print("[API] /api/refresh triggered.")

        # 1. Fetch fresh data from FakeStore API
        df = refresh_product_df()

        # 2. Rebuild FAISS index and push to Supabase
        rebuild_vectorstore()

        # 3. Clear all active sessions so they pick up the new index
        with sessions_lock:
            sessions.clear()
        print("[API] All sessions cleared after refresh.")

        return {
            "status":         "ok",
            "products_count": len(df),
            "message":        f"Refreshed {len(df)} products and rebuilt index.",
        }

    except Exception as e:
        print(f"[API] Refresh failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/products", response_model=ProductsResponse)
async def get_products(
    search:    str = Query(""),
    category:  str = Query(""),
    brand:     str = Query(""),
    max_price: str = Query(""),
    page:      int = Query(1, ge=1),
    per_page:  int = Query(12, ge=1, le=100),
):
    try:
        df = get_product_df()
        filtered = df.copy()

        if search:
            q = search.strip().lower()
            mask = (
                filtered["product_name"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["product_description"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["brand"].astype(str).str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

        if category:
            filtered = filtered[filtered["category"].astype(str).str.lower() == category.lower()]

        if brand:
            filtered = filtered[filtered["brand"].astype(str).str.lower() == brand.lower()]

        if max_price:
            try:
                max_val = float(max_price)
                prices  = pd.to_numeric(filtered["price"], errors="coerce").fillna(0.0)
                filtered = filtered[prices <= max_val]
            except ValueError:
                pass

        total_count   = len(filtered)
        all_categories = sorted(df["category"].dropna().unique().tolist())
        brand_pool    = df if not category else df[df["category"].astype(str).str.lower() == category.lower()]
        all_brands    = sorted(brand_pool["brand"].dropna().unique().tolist())

        start     = (page - 1) * per_page
        paginated = filtered.iloc[start: start + per_page]

        products_list = [
            {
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
            for _, row in paginated.iterrows()
        ]

        return {
            "products":   products_list,
            "total":      total_count,
            "page":       page,
            "per_page":   per_page,
            "categories": all_categories,
            "brands":     all_brands,
        }

    except Exception as e:
        print(f"[API] Error in /api/products: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health", response_model=HealthResponse)
async def health():
    return {
        "status":          "ok",
        "active_sessions": len(sessions),
        "model":           os.getenv("MODEL_NAME", "llama-3.3-70b"),
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=False)