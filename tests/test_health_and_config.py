import io
import json
from dataclasses import replace

from app import health
from app.catalog import Database
from app.config import Settings


def _fake_tags(monkeypatch, names):
    def fake_urlopen(url, timeout=3):
        return io.StringIO(json.dumps({"models": [{"name": n} for n in names]}))

    class Ctx(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(health.urllib.request, "urlopen", lambda url, timeout=3: Ctx(json.dumps({"models": [{"name": n} for n in names]})))


def test_health_ok(monkeypatch):
    _fake_tags(monkeypatch, [Settings().llm_model, "nomic-embed-text:latest"])
    assert health.check_ollama(Settings()).ok


def test_health_reports_missing_model(monkeypatch):
    _fake_tags(monkeypatch, ["nomic-embed-text:latest"])
    result = health.check_ollama(Settings())
    model = Settings().llm_model
    assert not result.ok and result.missing == [model] and f"ollama pull {model}" in result.detail


def test_health_reports_ollama_down(monkeypatch):
    import urllib.error

    def boom(url, timeout=3):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(health.urllib.request, "urlopen", boom)
    result = health.check_ollama(Settings())
    assert not result.ok and not result.reachable and "Start the Ollama app" in result.detail


def test_signature_changes_with_embedding_model_and_chunking():
    base = Settings()
    assert base.index_signature == Settings().index_signature
    assert replace(base, embed_model="other").index_signature != base.index_signature
    assert replace(base, chunk_size=500).index_signature != base.index_signature
    assert replace(base, llm_model="other-chat-model").index_signature == base.index_signature


def test_env_settings(monkeypatch):
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("TOP_K", "not-a-number")
    monkeypatch.setenv("EXAMPLE_QUESTIONS", "One?|Two?")
    s = Settings.from_env()
    assert s.llm_model == "llama3.2:3b" and s.top_k == 3 and s.examples == ["One?", "Two?"]


def test_chat_history_can_be_cleared(tmp_path):
    db = Database(tmp_path / "x.db")
    db.add_history("q", "a", [])
    assert db.clear_history() == 1


def test_default_models_and_thinking_setting(monkeypatch):
    s = Settings()
    assert s.llm_model == "qwen3.5:2b" and s.embed_model == "nomic-embed-text" and s.thinking == "off"
    assert s.top_k == 3 and s.examples == [] and s.keep_alive_minutes == 30 and s.warm_up is True
    monkeypatch.setenv("OLLAMA_THINKING", "banana")
    assert Settings.from_env().thinking == "off"
    monkeypatch.setenv("OLLAMA_THINKING", "AUTO")
    assert Settings.from_env().thinking == "auto"


def test_thinking_mode_reaches_the_chat_client():
    from app.models import make_llm

    assert make_llm(Settings()).reasoning is False
    assert make_llm(Settings(thinking="on")).reasoning is True
    assert make_llm(Settings(), thinking="auto").reasoning is None


def test_keep_alive_and_warm_up_settings(monkeypatch):
    assert Settings().keep_alive_seconds == 1800
    assert replace(Settings(), keep_alive_minutes=5).keep_alive_seconds == 300
    assert replace(Settings(), keep_alive_minutes=-1).keep_alive_seconds == -1  # keep loaded forever
    monkeypatch.setenv("KEEP_ALIVE_MINUTES", "10")
    monkeypatch.setenv("WARM_UP", "false")
    s = Settings.from_env()
    assert s.keep_alive_seconds == 600 and s.warm_up is False


def test_keep_alive_reaches_both_models():
    from app.models import make_embeddings, make_llm

    s = replace(Settings(), keep_alive_minutes=7)
    assert make_llm(s).keep_alive == 420 and make_embeddings(s).keep_alive == 420
    assert make_llm(s, num_predict=1).num_predict == 1


def test_blank_example_questions_mean_no_examples(monkeypatch):
    monkeypatch.setenv("EXAMPLE_QUESTIONS", "")
    assert Settings.from_env().examples == []
    monkeypatch.setenv("EXAMPLE_QUESTIONS", "One?|Two?|Three?|Four?|Five?")
    assert Settings.from_env().examples == ["One?", "Two?", "Three?", "Four?"]  # at most four


def test_warm_up_loads_both_models_and_never_raises(monkeypatch):
    from app import models

    calls = []

    class FakeEmb:
        def embed_query(self, text):
            calls.append("embed")

    class FakeChat:
        def invoke(self, text):
            calls.append("chat")

    monkeypatch.setattr(models, "make_embeddings", lambda s, model=None: FakeEmb())
    monkeypatch.setattr(models, "make_llm", lambda s, thinking=None, num_predict=None: FakeChat())
    models.warm_up_models(Settings())
    assert calls == ["embed", "chat"]

    def boom(*a, **k):
        raise ConnectionError("Ollama is down")

    monkeypatch.setattr(models, "make_embeddings", boom)
    models.warm_up_models(Settings())  # must only log a warning
