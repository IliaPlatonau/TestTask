from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    chat_model: str
    chat_reasoning: bool
    chat_num_ctx: int
    chat_num_predict: int
    chat_num_thread: int
    chat_keep_alive: str
    embedding_model: str
    chroma_dir: Path
    chroma_collection: str
    use_vector_retrieval: bool
    include_tables: bool
    chunk_size: int
    chunk_overlap: int
    bm25_k: int
    vector_k: int
    context_k: int


def get_settings() -> Settings:
    chroma_dir = Path(os.getenv("CHROMA_DIR", "./data/chroma")).resolve()
    chroma_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        chat_model=os.getenv("CHAT_MODEL", "qwen3:4b"),
        chat_reasoning=os.getenv("CHAT_REASONING", "false").lower() == "true",
        chat_num_ctx=int(os.getenv("CHAT_NUM_CTX", "2048")),
        chat_num_predict=int(os.getenv("CHAT_NUM_PREDICT", "128")),
        chat_num_thread=int(os.getenv("CHAT_NUM_THREAD", "8")),
        chat_keep_alive=os.getenv("CHAT_KEEP_ALIVE", "30m"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        chroma_dir=chroma_dir,
        chroma_collection=os.getenv("CHROMA_COLLECTION", "uploaded_doc_chunks"),
        use_vector_retrieval=os.getenv("USE_VECTOR_RETRIEVAL", "false").lower() == "true",
        include_tables=os.getenv("INCLUDE_TABLES", "false").lower() == "true",
        chunk_size=int(os.getenv("CHUNK_SIZE", "1400")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        bm25_k=int(os.getenv("BM25_K", "6")),
        vector_k=int(os.getenv("VECTOR_K", "6")),
        context_k=int(os.getenv("CONTEXT_K", "5")),
    )
