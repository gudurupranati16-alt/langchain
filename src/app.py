import os
import uuid
import threading
from collections import OrderedDict
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from chain import build_chain, ask
from data_loader import get_product_df
from vectorstore import DATA_PATH

load_dotenv()

app = Flask(__name__)
CORS(app)

# ── Serve Frontend ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory('../static', 'index.html')


# ── Session store ─────────────────────────────────────────────────────────────
MAX_SESSIONS = 50
sessions = OrderedDict()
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


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/session", methods=["POST"])
def create_session():
    session_id = str(uuid.uuid4())
    get_or_create_chain(session_id)
    return jsonify({"session_id": session_id})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Request body required"}), 400

    session_id = data.get("session_id")
    message = data.get("message", "").strip()

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not message:
        return jsonify({"error": "message cannot be empty"}), 400

    chain = get_or_create_chain(session_id)

    try:
        response = ask(chain, message)
        return jsonify({
            "session_id": session_id,
            "answer": response["answer"],
            "sources": response["sources"],
        })
    except Exception as e:
        print(f"[API] Error in /api/chat: {e}")
        return jsonify({"error": "Something went wrong. Please try again."}), 500


@app.route("/api/reset", methods=["POST"])
def reset_session():
    data = request.get_json()
    session_id = data.get("session_id")

    if session_id and session_id in sessions:
        del sessions[session_id]
        print(f"[API] Session reset: {session_id}")

    new_id = str(uuid.uuid4())
    get_or_create_chain(new_id)
    return jsonify({"session_id": new_id, "message": "Session reset successfully"})


@app.route("/api/products", methods=["GET"])
def get_products():
    try:
        search_query = request.args.get("search", "").strip().lower()
        category = request.args.get("category", "").strip()
        brand = request.args.get("brand", "").strip()
        max_price = request.args.get("max_price", "").strip()
        page = int(request.args.get("page", 1))
        per_page = int(request.args.get("per_page", 12))

        df = get_product_df(DATA_PATH)
        filtered_df = df.copy()

        if search_query:
            mask = (
                filtered_df["product_name"].astype(str).str.lower().str.contains(search_query, na=False) |
                filtered_df["product_description"].astype(str).str.lower().str.contains(search_query, na=False) |
                filtered_df["brand"].astype(str).str.lower().str.contains(search_query, na=False)
            )
            filtered_df = filtered_df[mask]

        if category:
            filtered_df = filtered_df[filtered_df["category"].astype(str).str.lower() == category.lower()]

        if brand:
            filtered_df = filtered_df[filtered_df["brand"].astype(str).str.lower() == brand.lower()]

        if max_price:
            try:
                max_val = float(max_price)
                prices = pd.to_numeric(filtered_df["price"], errors="coerce").fillna(0.0)
                filtered_df = filtered_df[prices <= max_val]
            except ValueError:
                pass

        total_count = len(filtered_df)

        categories = sorted(df["category"].dropna().unique().tolist())
        if category:
            brand_df = df[df["category"].astype(str).str.lower() == category.lower()]
        else:
            brand_df = df
        brands = sorted(brand_df["brand"].dropna().unique().tolist())

        # Paginate
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        paginated_df = filtered_df.iloc[start_idx:end_idx]

        products_list = []
        for _, row in paginated_df.iterrows():
            products_list.append({
                "product_id": str(row.get("product_id", "")),
                "name": str(row.get("product_name", "")),
                "category": str(row.get("category", "")),
                "subcategory": str(row.get("subcategory", "")),
                "brand": str(row.get("brand", "")),
                "price": str(row.get("price", "")),
                "rating": str(row.get("rating_avg", "")),
                "reviews": str(row.get("review_count", "")),
                "stock": str(row.get("stock_quantity", "")),
                "description": str(row.get("product_description", "")),
            })

        return jsonify({
            "products": products_list,
            "total": total_count,
            "page": page,
            "per_page": per_page,
            "categories": categories,
            "brands": brands
        })
    except Exception as e:
        print(f"[API] Error in /api/products: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "active_sessions": len(sessions),
        "model": os.getenv("MODEL_NAME", "llama-3.3-70b"),
    })


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[API] Starting LangChain Product Chatbot API...")
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
    )