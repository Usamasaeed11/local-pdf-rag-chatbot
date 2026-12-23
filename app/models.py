"""Creates the Ollama chat and embedding clients. Model names come from the settings."""
from __future__ import annotations

import logging

from app.config import Settings

log = logging.getLogger(__name__)


def make_embeddings(settings: Settings, model: str | None = None):
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=model or settings.embed_model,
        base_url=settings.ollama_base_url,
        keep_alive=settings.keep_alive_seconds,
    )


def make_llm(settings: Settings, thinking: str | None = None, num_predict: int | None = None):
    """Chat model. `thinking` is off | on | auto; "auto" leaves the model's own default untouched."""
    from langchain_ollama import ChatOllama

    reasoning = {"off": False, "on": True}.get(thinking or settings.thinking)  # auto -> None
    extra = {} if num_predict is None else {"num_predict": num_predict}
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        num_ctx=settings.num_ctx,
        reasoning=reasoning,
        keep_alive=settings.keep_alive_seconds,
        **extra,
    )


def warm_up_models(settings: Settings) -> None:
    """Load both models into memory now, so the first real question does not wait for them."""
    import time

    started = time.perf_counter()
    try:
        make_embeddings(settings).embed_query("warm up")
        make_llm(settings, num_predict=1).invoke("Hi")
        log.info("Models are loaded and ready (%.1fs).", time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - warming up is a nice-to-have, never fatal
        log.warning("Could not warm up the models: %s", exc)
