"""Central configuration for TBM-Product-RAG (local .env + Streamlit Cloud secrets)."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
CORPUS_PATH: Path = DATA_DIR / "corpus.jsonl"
TAXONOMY_PATH: Path = DATA_DIR / "tbm_taxonomy_v5.json"
INDEX_DIR: Path = DATA_DIR / "index"
FAISS_INDEX_PATH: Path = INDEX_DIR / "faiss.index"
BM25_PATH: Path = INDEX_DIR / "bm25.pkl"
METADATA_PATH: Path = INDEX_DIR / "metadata.json"

EVAL_DIR: Path = BASE_DIR / "eval"
BENCHMARK_PATH: Path = EVAL_DIR / "benchmark.json"
RESULTS_DIR: Path = EVAL_DIR / "results"

load_dotenv(BASE_DIR / ".env")


def get_setting(key: str, default: str = "") -> str:
    """Read setting from Streamlit secrets if available, else environment."""
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


EMBEDDING_MODEL: str = get_setting(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
DEFAULT_TOP_K: int = int(get_setting("DEFAULT_TOP_K", "5") or "5")
RRF_K: int = int(get_setting("RRF_K", "60") or "60")

GROQ_API_KEY: str = get_setting("GROQ_API_KEY", "")
GROQ_MODEL: str = get_setting("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

GEMINI_API_KEY: str = get_setting("GEMINI_API_KEY", "")
GEMINI_MODEL: str = get_setting("GEMINI_MODEL", "gemini-2.5-flash")
