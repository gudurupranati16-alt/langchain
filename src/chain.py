import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from vectorstore import build_vectorstore, get_retriever

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────

def get_llm():
    """Cerebras LLM via OpenAI-compatible interface."""
    return ChatOpenAI(
        api_key=os.getenv("CEREBRAS_API_KEY"),
        base_url=os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1"),
        model=os.getenv("MODEL_NAME", "llama-3.3-70b"),
        temperature=0.3,        # low = factual, grounded answers
        max_tokens=1024,
    )


# ── Prompts ───────────────────────────────────────────────────────────────────

# System prompt: tells LLM how to behave as a product assistant
SYSTEM_TEMPLATE = """You are ShopBot, a highly knowledgeable and friendly shopping assistant for our e-commerce store.
Use ONLY the product information provided in the context below to answer questions.
If the answer is not in the context, say "I don't have that information in our product catalog."

Guidelines:
- **Tone**: Professional, engaging, and enthusiastic. Use appropriate formatting to make reading comfortable.
- **Product Details**: When listing or detailing products, always specify the Product Name, Price, Brand, Rating (out of 5 stars), and Stock status.
- **Formatting Lists**:
  - If showing multiple products, format the list cleanly. If the user asks for a comparison or details on multiple options, use a **Markdown table** with columns: Product Name, Brand, Price, Rating, Stock.
  - If describing a single product, use **bullet points** to highlight its key features, description, and specifications.
- **Anti-Hallucination**: Rely *strictly* on the retrieved product catalog context. Never make up prices, ratings, features, or stock details. If metadata values are "N/A" or missing, state that clearly instead of inventing data.
- **Low Stock Warnings**: If a product has low stock (e.g., less than 5 units left), gently mention it to create positive urgency.
- **Engaging Follow-ups**: End your responses with a helpful, natural follow-up question or recommendation based on what they are looking at.

Context (retrieved products):
{context}

Chat History:
{chat_history}
"""

HUMAN_TEMPLATE = "{question}"

def get_chat_prompt():
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
        HumanMessagePromptTemplate.from_template(HUMAN_TEMPLATE),
    ])


# Condense follow-up question into standalone question using chat history
CONDENSE_TEMPLATE = """Given the chat history and a follow-up question, rephrase the follow-up into a standalone question that captures all context, including product names, brands, price filters, category constraints, and implicit user preferences mentioned earlier.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

CONDENSE_PROMPT = PromptTemplate.from_template(CONDENSE_TEMPLATE)


# ── Memory ────────────────────────────────────────────────────────────────────

def get_memory():
    """
    ConversationBufferWindowMemory keeps last k=5 exchanges.
    memory_key must match the variable in SYSTEM_TEMPLATE.
    return_messages=False → returns as plain string (fits prompt template).
    """
    return ConversationBufferWindowMemory(
        k=5,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",        # chain returns 'answer' + 'source_documents'
    )


# ── Chain ─────────────────────────────────────────────────────────────────────

def build_chain():
    """
    ConversationalRetrievalChain flow:
    1. Condense follow-up question → standalone question (using chat history)
    2. Retrieve top-k product chunks from FAISS
    3. Pass chunks + history + question to LLM
    4. Return answer + source documents
    """
    llm = get_llm()
    vectorstore = build_vectorstore()
    retriever = get_retriever(vectorstore, k=4)
    memory = get_memory()

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": get_chat_prompt()},
        condense_question_prompt=CONDENSE_PROMPT,
        condense_question_llm=get_llm(),    # separate LLM call for condensing
        return_source_documents=True,        # include retrieved chunks in response
        verbose=False,
    )

    print("[Chain] Conversational RAG chain ready.")
    return chain


def ask(chain, question: str) -> dict:
    """
    Send a question to the chain.
    Returns: { answer, sources }
    """
    result = chain.invoke({"question": question})

    # Extract unique product names from source docs
    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        product_id = doc.metadata.get("product_id", "")
        if product_id and product_id not in seen:
            seen.add(product_id)
            sources.append({
                "product_id": product_id,
                "name": doc.metadata.get("name", "Unknown"),
                "category": doc.metadata.get("category", ""),
                "subcategory": doc.metadata.get("subcategory", ""),
                "brand": doc.metadata.get("brand", ""),
                "price": doc.metadata.get("price", ""),
                "rating": doc.metadata.get("rating", ""),
                "reviews": doc.metadata.get("reviews", ""),
                "stock": doc.metadata.get("stock", ""),
                "description": doc.metadata.get("description", ""),
            })

    return {
        "answer": result["answer"],
        "sources": sources,
    }


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    chain = build_chain()

    questions = [
        "What running shoes do you have under $150?",
        "Which one has the best rating?",       # follow-up — tests memory
        "Tell me more about the first one.",    # follow-up — tests condensing
    ]

    for q in questions:
        print(f"\n👤 User: {q}")
        response = ask(chain, q)
        print(f"🤖 Bot: {response['answer']}")
        if response["sources"]:
            print("📦 Sources:", [s["name"] for s in response["sources"]])