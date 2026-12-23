"""Runs the real Streamlit page with fake Ollama pieces."""
import html
import shutil
import threading
import time
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import health, models
from conftest import FakeEmbeddings, FakeLLM, GatedLLM

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "documents" / "Introduction-to-AI-Demo.pdf"
ANSWER = "RAG searches documents first, then answers from them [S1]."
QUESTION = "What is retrieval-augmented generation?"


@pytest.fixture
def page(tmp_path, monkeypatch):
    docs = tmp_path / "documents"
    docs.mkdir()
    shutil.copy(DEMO, docs / DEMO.name)
    monkeypatch.setenv("DOCUMENTS_DIR", str(docs))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("MAX_DISTANCE", "0.9")
    monkeypatch.setenv("WARM_UP", "false")
    monkeypatch.setattr(health, "check_ollama", lambda s, timeout=3.0: health.Health(ok=True, reachable=True))
    monkeypatch.setattr(models, "make_embeddings", lambda settings, model=None: FakeEmbeddings())
    monkeypatch.setattr(models, "make_llm", lambda settings, thinking=None, num_predict=None: FakeLLM([ANSWER]))
    st.cache_resource.clear()
    yield lambda: AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=60)
    st.cache_resource.clear()


def body(at) -> str:
    """Everything the visitor can read on the page (not the CSS)."""
    parts = [m.value for m in at.markdown if not m.value.lstrip().startswith("<style>")]
    parts += [b.label for b in at.button] + [e.label for e in at.expander]
    return html.unescape(" ".join(parts)).lower()


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    return at


def settle(at):
    """Wait for the background worker, then draw the page once more."""
    assert at.session_state["chat"].wait_idle(10)
    return at.run()


def test_welcome_page_is_clean_and_has_no_demo_questions(page):
    at = page().run()
    assert not at.exception
    text = body(at)
    assert "how can i help you today" in text and "knowledge assistant" in text
    assert "grounded answers" in text and "private" in text and "honest" in text
    assert "try asking" not in text and "what is an embedding" not in text
    assert not [b for b in at.button if b.key and b.key.startswith("example_")]
    for hidden in ("chunk", "embedding", "indexed", "pdf", "top-k", "temperature", "distance"):
        assert hidden not in text
    assert len(at.sidebar.children) == 0
    assert at.chat_input[0].placeholder == "Ask a question..."


def test_question_gets_answer_with_sources(page):
    at = settle(ask(page().run(), QUESTION))
    assert not at.exception
    text = body(at)
    assert QUESTION.lower() in text and "rag searches documents first" in text and "[1]" in text
    assert [e.label for e in at.expander] == ["Sources"]
    assert "[s1]" not in text


def test_send_arrow_turns_into_a_stop_button_while_answering(page, monkeypatch):
    seen = {}
    real_chat_input = st.chat_input

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_chat_input(*args, **kwargs)

    monkeypatch.setattr(st, "chat_input", spy)
    page().run()
    assert seen["submit_mode"] == "stop"  # Streamlit's built-in mode: the arrow becomes Stop, the box is locked


def test_the_page_waits_for_the_whole_answer(page, monkeypatch):
    """The page run stays alive until the answer is finished (that is what shows the Stop arrow)."""
    release = threading.Event()
    llm = GatedLLM(["Slow ", "answer [S1]."], release, block_before=1)
    monkeypatch.setattr(models, "make_llm", lambda settings, thinking=None, num_predict=None: llm)
    threading.Timer(0.6, release.set).start()
    started = time.monotonic()

    at = page().run()
    at = ask(at, QUESTION)

    assert time.monotonic() - started >= 0.5  # the run did not return before the answer was written
    assert "slow answer" in body(at) and "writing the answer" not in body(at)


def test_pressing_stop_on_the_page_stops_the_answer_too(page, monkeypatch):
    """Streamlit ends the page run when the arrow (Stop) is pressed; the answer must stop as well."""
    from streamlit.runtime.scriptrunner import StopException

    release = threading.Event()
    llm = GatedLLM([ANSWER], release)  # still "reading the question"
    monkeypatch.setattr(models, "make_llm", lambda settings, thinking=None, num_predict=None: llm)
    real_sleep = time.sleep

    def sleep_then_stop(seconds):
        if threading.current_thread().name.startswith("ScriptRunner"):
            raise StopException()  # what Streamlit does inside the script when Stop is pressed
        real_sleep(seconds)

    at = page().run()
    monkeypatch.setattr(time, "sleep", sleep_then_stop)
    ask(at, QUESTION)
    monkeypatch.setattr(time, "sleep", real_sleep)

    chat = at.session_state["chat"]
    end = time.monotonic() + 4
    while time.monotonic() < end and chat.snapshot()[0].status != "stopped":
        time.sleep(0.05)
    release.set()
    assert chat.wait_idle(5)
    assert chat.snapshot()[0].status == "stopped"


def test_an_answer_stopped_elsewhere_shows_stopped_and_nothing_animated(page, monkeypatch):
    release = threading.Event()
    llm = GatedLLM([ANSWER], release)
    monkeypatch.setattr(models, "make_llm", lambda settings, thinking=None, num_predict=None: llm)
    from app.jobs import ChatSession

    real_submit = ChatSession.submit

    def submit_and_stop_soon(self, question):
        turn = real_submit(self, question)
        threading.Timer(0.4, self.stop).start()
        return turn

    monkeypatch.setattr(ChatSession, "submit", submit_and_stop_soon)
    at = page().run()
    at = ask(at, QUESTION)
    release.set()

    text = body(at)
    assert "stopped" in text and "writing the answer" not in text and "searching the documents" not in text


def test_no_result_when_model_finds_nothing(page, monkeypatch):
    monkeypatch.setattr(models, "make_llm", lambda settings, thinking=None, num_predict=None: FakeLLM(["NO_ANSWER"]))
    at = settle(ask(page().run(), QUESTION))
    assert "no result found." in body(at) and not at.expander


def test_no_result_when_nothing_is_close_enough(page, monkeypatch):
    monkeypatch.setenv("MAX_DISTANCE", "0.2")
    at = settle(ask(page().run(), "zebra volcano saxophone"))
    assert "no result found." in body(at)


def test_not_ready_message_when_ollama_is_down(page, monkeypatch):
    monkeypatch.setattr(
        health, "check_ollama", lambda s, timeout=3.0: health.Health(ok=False, reachable=False, detail="down")
    )
    at = page().run()
    assert not at.exception
    text = body(at)
    assert "isn't ready yet" in text and "try again" in text
    assert not at.chat_input


def test_new_chat_clears_the_conversation(page):
    at = settle(ask(page().run(), QUESTION))
    assert len(at.chat_message) == 2
    at.button(key="new_chat").click().run()
    assert len(at.chat_message) == 0 and "how can i help you today" in body(at)


def test_optional_example_questions_can_be_switched_on(page, monkeypatch):
    monkeypatch.setenv("EXAMPLE_QUESTIONS", "What is an embedding?|Why run locally?")
    at = page().run()
    assert [b.label for b in at.button if b.key and b.key.startswith("example_")] == ["What is an embedding?", "Why run locally?"]
    at.button(key="example_0").click().run()
    at = settle(at)
    assert "what is an embedding?" in body(at) and len(at.chat_message) == 2


def test_models_are_warmed_up_once_in_the_background(page, monkeypatch):
    monkeypatch.setenv("WARM_UP", "true")
    calls = []
    monkeypatch.setattr(models, "warm_up_models", lambda settings: calls.append(settings.llm_model))
    at = page().run()
    at.run()
    time.sleep(0.2)
    assert calls == ["qwen3.5:2b"]  # once, however often the page redraws
