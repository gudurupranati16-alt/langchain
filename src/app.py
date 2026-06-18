import os
import uuid
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from chain import build_chain, ask

load_dotenv()

app = Flask(__name__)
CORS(app)

# ── Serve Frontend ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory('../static', 'index.html')


# ── Session store ─────────────────────────────────────────────────────────────
sessions: dict = {}

def get_or_create_chain(session_id: str):
    if session_id not in sessions:
        print(f"[API] Creating new chain for session: {session_id}")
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
        debug=True,
    )