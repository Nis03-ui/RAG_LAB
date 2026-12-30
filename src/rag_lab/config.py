"""Application configuration."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("RAG_LAB_HOME", PROJECT_ROOT / "storage")).expanduser()
DATABASE_PATH = DATA_DIR / "rag_lab.sqlite3"
USERS_DIR = DATA_DIR / "users"

EMBEDDING_MODEL_NAME = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def ensure_storage_dirs() -> None:
    """Create runtime directories when the application starts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    USERS_DIR.mkdir(parents=True, exist_ok=True)
