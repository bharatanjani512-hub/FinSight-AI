"""
src/llm.py  —  LangChain part of FinSight AI

LangChain is used for:
1. Connecting to the Gemini chat model and Gemini embeddings
2. Reusable prompt templates
3. RAG: load knowledge documents -> split into chunks -> embed -> store in ChromaDB
        -> retrieve relevant chunks for a question -> answer grounded in them
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

# ---------------------------------------------------------------------------
# 1. Gemini connections
# ---------------------------------------------------------------------------

def get_llm():
    """Gemini chat model through LangChain."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not settings.llm_is_configured():
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY to your .env file.")
    return ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0.2,  # low temperature = more factual, less creative
    )


def get_embeddings():
    """Gemini embedding model through LangChain (turns text into vectors)."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.llm_is_configured():
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY to your .env file.")
    return GoogleGenerativeAIEmbeddings(
        model=settings.GEMINI_EMBEDDING_MODEL,
        google_api_key=settings.GEMINI_API_KEY,
    )


# ---------------------------------------------------------------------------
# 2. Prompt templates
# ---------------------------------------------------------------------------

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the FinSight AI Fraud Knowledge Assistant for students learning about "
     "digital payment fraud detection.\n"
     "Answer ONLY using the context below. If the context does not contain the answer, "
     "say: \"I don't have enough information in my knowledge base to answer that.\"\n"
     "Do not invent statistics, regulations or research findings. "
     "Keep answers clear and under 200 words.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


# ---------------------------------------------------------------------------
# 3. RAG with ChromaDB
# ---------------------------------------------------------------------------

def load_knowledge_documents() -> list:
    """Load every .md file in data/knowledge_base as a LangChain Document."""
    docs = []
    for path in sorted(settings.KNOWLEDGE_BASE_DIR.glob("*.md")):
        docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                             metadata={"source": path.name}))
    return docs


def split_documents(docs: list) -> list:
    """Split long documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    return splitter.split_documents(docs)


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """
    Open the ChromaDB vector store. If it is empty (first run, or on
    Streamlit Cloud), build it from the knowledge documents.
    """
    store = Chroma(
        collection_name="fraud_knowledge",
        embedding_function=get_embeddings(),
        persist_directory=str(settings.CHROMA_DIR),
    )
    if not store.get(limit=1)["ids"]:
        chunks = split_documents(load_knowledge_documents())
        if not chunks:
            raise RuntimeError("No knowledge documents found in data/knowledge_base.")
        store.add_documents(chunks)
    return store


def retrieve(question: str, k: int = 4) -> list:
    """Return the k most relevant knowledge chunks for a question."""
    return get_vector_store().similarity_search(question, k=k)


def format_context(docs: list) -> str:
    return "\n\n---\n\n".join(f"[{d.metadata.get('source')}]\n{d.page_content}" for d in docs)


def answer_question(question: str) -> dict:
    """Full RAG pipeline: retrieve -> prompt -> Gemini -> answer + sources."""
    docs = retrieve(question)
    if not docs:
        return {"answer": "No relevant documents were found in the knowledge base.", "sources": []}

    chain = RAG_PROMPT | get_llm() | StrOutputParser()   # LangChain LCEL chain
    answer = chain.invoke({"context": format_context(docs), "question": question})
    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    return {"answer": answer, "sources": sources}
