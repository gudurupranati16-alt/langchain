import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from vectorstore import get_vectorstore, get_retriever

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────

def get_llm():
    return ChatOpenAI(
        api_key=os.getenv("CEREBRAS_API_KEY"),
        base_url=os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1"),
        model=os.getenv("MODEL_NAME", "llama-3.3-70b"),
        temperature=0.3,
        max_tokens=1024,
    )


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_TEMPLATE = """You are ShopBot, a highly knowledgeable and friendly shopping assistant for our e-commerce store.
Use ONLY the product information provided in the context below to answer questions.
If the answer is not in the context, say "I don't have that information in our product catalog."

Guidelines:
- **Tone**: Professional, engaging, and enthusiastic.
- **Product Details**: Always specify Product Name, Price, Brand, Rating (out of 5 stars), and Stock status.
- **Formatting Lists**: Use a Markdown table for multiple products; bullet points for a single product.
- **Anti-Hallucination**: Rely strictly on the retrieved context. Never invent prices, ratings, or features.
- **Low Stock Warnings**: If stock < 5, mention it gently.
- **Engaging Follow-ups**: End with a helpful follow-up question or recommendation.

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


CONDENSE_TEMPLATE = """Given the chat history and a follow-up question, rephrase the follow-up into a standalone question.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

CONDENSE_PROMPT = PromptTemplate.from_template(CONDENSE_TEMPLATE)


# ── Memory ────────────────────────────────────────────────────────────────────

def get_memory():
    return ConversationBufferWindowMemory(
        k=5,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )


# ── Chain ─────────────────────────────────────────────────────────────────────

def build_chain():
    llm        = get_llm()
    vs         = get_vectorstore()          # uses in-memory singleton
    retriever  = get_retriever(vs, k=4)
    memory     = get_memory()

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": get_chat_prompt()},
        condense_question_prompt=CONDENSE_PROMPT,
        condense_question_llm=get_llm(),
        return_source_documents=True,
        verbose=False,
    )

    print("[Chain] Conversational RAG chain ready.")
    return chain


def ask(chain, question: str) -> dict:
    result = chain.invoke({"question": question})

    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        product_id = doc.metadata.get("product_id", "")
        if product_id and product_id not in seen:
            seen.add(product_id)
            sources.append({
                "product_id":  product_id,
                "name":        doc.metadata.get("name", "Unknown"),
                "category":    doc.metadata.get("category", ""),
                "subcategory": doc.metadata.get("subcategory", ""),
                "brand":       doc.metadata.get("brand", ""),
                "price":       doc.metadata.get("price", ""),
                "rating":      doc.metadata.get("rating", ""),
                "reviews":     doc.metadata.get("reviews", ""),
                "stock":       doc.metadata.get("stock", ""),
                "description": doc.metadata.get("description", ""),
            })

    return {"answer": result["answer"], "sources": sources}