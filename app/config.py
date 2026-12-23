"""Settings, read from environment variables or an optional .env file."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Bump this when the way text is read or cleaned changes: every index is then rebuilt safely.
PIPELINE_VERSION = "2"

def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _thinking_mode() -> str:
    mode = _env("OLLAMA_THINKING", "off").lower()
    return mode if mode in {"off", "on", "auto"} else "off"


def _path(name: str, default: str) -> Path:
    path = Path(_env(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:2b"
    embed_model: str = "nomic-embed-text"
    num_ctx: int = 4096
    temperature: float = 0.1
    thinking: str = "off"  # off | on | auto  (for models that can "think" before answering)
    keep_alive_minutes: int = 30  # how long Ollama keeps the models in memory after a request (-1 = forever)
    warm_up: bool = True  # load the models in the background when the app starts

    # Folders
    documents_dir: Path = PROJECT_ROOT / "documents"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    data_dir: Path = PROJECT_ROOT / "data"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Indexing
    chunk_size: int = 900
    chunk_overlap: int = 150
    embed_batch_size: int = 32
    max_pdf_mb: int = 50
    max_pdf_pages: int = 500

    # Search and answers
    top_k: int = 3
    rerank: bool = True  # re-sort the closest chunks with a second signal (see app/postprocess.py)
    max_distance: float = 0.7  # chunks farther than this are treated as "no match"

    # Look and feel
    app_title: str = "Knowledge Assistant"
    app_tagline: str = "Ask a question and get answers from our documents."
    example_questions: str = ""  # optional clickable examples on the welcome screen, separated by |
    show_sources: bool = True

    # Privacy and logging
    save_chat_history: bool = False
    log_level: str = "INFO"
    debug_logging: bool = False  # when true, retrieved passages are written to the log

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def keep_alive_seconds(self) -> int:
        return -1 if self.keep_alive_minutes < 0 else self.keep_alive_minutes * 60

    @property
    def examples(self) -> list[str]:
        return [q.strip() for q in self.example_questions.split("|") if q.strip()][:4]

    @property
    def index_signature(self) -> str:
        """Identifies what an index depends on: embedding model, chunking and how text is cleaned."""
        raw = f"{self.embed_model}|{self.chunk_size}|{self.chunk_overlap}|{PIPELINE_VERSION}"
        return hashlib.sha256(raw.encode()).hexdigest()[:10]

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ollama_base_url=_env("OLLAMA_BASE_URL", cls.ollama_base_url),
            llm_model=_env("OLLAMA_LLM_MODEL", cls.llm_model),
            embed_model=_env("OLLAMA_EMBED_MODEL", cls.embed_model),
            num_ctx=_int("OLLAMA_NUM_CTX", cls.num_ctx),
            temperature=_float("TEMPERATURE", cls.temperature),
            thinking=_thinking_mode(),
            keep_alive_minutes=_int("KEEP_ALIVE_MINUTES", cls.keep_alive_minutes),
            warm_up=_bool("WARM_UP", cls.warm_up),
            documents_dir=_path("DOCUMENTS_DIR", "documents"),
            chroma_dir=_path("CHROMA_PERSIST_DIR", "chroma_db"),
            data_dir=_path("DATA_DIR", "data"),
            logs_dir=_path("LOGS_DIR", "logs"),
            chunk_size=_int("CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_int("CHUNK_OVERLAP", cls.chunk_overlap),
            embed_batch_size=_int("EMBED_BATCH_SIZE", cls.embed_batch_size),
            max_pdf_mb=_int("MAX_PDF_MB", cls.max_pdf_mb),
            max_pdf_pages=_int("MAX_PDF_PAGES", cls.max_pdf_pages),
            top_k=_int("TOP_K", cls.top_k),
            rerank=_bool("RERANK", cls.rerank),
            max_distance=_float("MAX_DISTANCE", cls.max_distance),
            app_title=_env("APP_TITLE", cls.app_title),
            app_tagline=_env("APP_TAGLINE", cls.app_tagline),
            example_questions=os.getenv("EXAMPLE_QUESTIONS", "").strip(),
            show_sources=_bool("SHOW_SOURCES", cls.show_sources),
            save_chat_history=_bool("SAVE_CHAT_HISTORY", cls.save_chat_history),
            log_level=_env("LOG_LEVEL", cls.log_level).upper(),
            debug_logging=_bool("DEBUG_LOGGING", cls.debug_logging),
        )


def get_settings() -> Settings:
    return Settings.from_env()
