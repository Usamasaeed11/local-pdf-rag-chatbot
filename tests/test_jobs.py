import logging
import threading
import time
from dataclasses import replace

import pytest

from app.jobs import ANSWER, DONE, ERROR, NO_KNOWLEDGE, NO_RESULT, NOT_READY, QUEUED, RUNNING, STOPPED, ChatSession
from app.sync import sync
from conftest import FakeLLM, GatedLLM, make_pdf


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def indexed(settings, db, client, embeddings):
    settings.documents_dir.mkdir(exist_ok=True)
    make_pdf(settings.documents_dir / "cats.pdf", ["Cats are small carnivorous mammals that sleep most of the day."])
    make_pdf(settings.documents_dir / "rain.pdf", ["Rainforests receive heavy rainfall and hold most species."])
    sync(settings, embeddings, db=db, client=client)


def make_session(settings, db, client, embeddings, llm, **kw):
    return ChatSession(settings, db, client, embeddings=embeddings, llm=llm, **kw)


def statuses(chat):
    return [t.status for t in chat.snapshot()]


def test_questions_are_answered_in_order_and_the_second_waits(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Cats sleep a lot [S1]."], release)
    chat = make_session(settings, db, client, embeddings, llm)

    chat.submit("How long do cats sleep?")
    chat.submit("What do cats eat?")
    assert wait_for(lambda: llm.started.is_set())

    assert statuses(chat) == [RUNNING, QUEUED]  # the second question waits in line
    assert chat.waiting() == 1 and chat.busy()

    release.set()
    assert chat.wait_idle()
    turns = chat.snapshot()
    assert [t.status for t in turns] == [DONE, DONE] and [t.kind for t in turns] == [ANSWER, ANSWER]
    assert "How long do cats sleep?" in llm.calls[0][1][1] and "What do cats eat?" in llm.calls[1][1][1]


def test_the_first_question_stays_while_a_second_is_sent(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Cats ", "sleep a lot [S1]."], release, block_before=1)
    chat = make_session(settings, db, client, embeddings, llm)
    chat.submit("How long do cats sleep?")
    assert wait_for(lambda: chat.snapshot()[0].text == "Cats ")

    chat.submit("And rainforests?")  # what the page does when you press Enter during an answer

    first = chat.snapshot()[0]
    assert first.question == "How long do cats sleep?" and first.status == RUNNING and first.text == "Cats "
    release.set()
    assert chat.wait_idle()
    assert chat.snapshot()[0].text == "Cats sleep a lot [S1]."


def test_stop_keeps_the_partial_answer_and_the_next_question_continues(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Cats sleep ", "a lot [S1]."], release, block_before=1)
    chat = make_session(settings, db, client, embeddings, llm)
    chat.submit("How long do cats sleep?")
    chat.submit("Do cats sleep during the day?")
    assert wait_for(lambda: chat.snapshot()[0].text == "Cats sleep ")

    chat.stop()

    assert wait_for(lambda: chat.snapshot()[0].status == STOPPED)
    release.set()
    assert chat.wait_idle()
    first, second = chat.snapshot()
    assert first.status == STOPPED and first.text == "Cats sleep "  # partial answer kept, nothing more added
    assert second.status == DONE and second.kind == ANSWER  # the queued question still ran
    assert llm.closed.wait(2)  # the stopped stream was really closed


def test_stop_works_even_before_the_first_word_arrives(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Never shown."], release, block_before=0)  # the model is still "reading" the question
    chat = make_session(settings, db, client, embeddings, llm)
    chat.submit("How long do cats sleep?")
    assert wait_for(lambda: llm.started.is_set())

    started = time.monotonic()
    chat.stop()

    assert wait_for(lambda: chat.snapshot()[0].status == STOPPED, timeout=3)
    assert time.monotonic() - started < 3 and chat.snapshot()[0].text == ""
    release.set()
    assert chat.wait_idle()


def test_new_chat_forgets_everything_and_stops_the_running_answer(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Hello ", "world."], release, block_before=1)
    chat = make_session(settings, db, client, embeddings, llm)
    chat.submit("How long do cats sleep?")
    chat.submit("What do cats eat?")
    assert wait_for(lambda: chat.snapshot() and chat.snapshot()[0].text == "Hello ")

    chat.clear()

    assert chat.snapshot() == [] and not chat.busy()
    release.set()
    time.sleep(0.3)
    assert chat.snapshot() == []  # nothing comes back from the old conversation
    chat.submit("How long do cats sleep?")  # and a new conversation works
    assert chat.wait_idle()
    assert chat.snapshot()[0].status == DONE


def test_unrelated_question_gives_no_result_without_calling_the_model(indexed, settings, db, client, embeddings):
    strict = replace(settings, max_distance=0.2)
    llm = FakeLLM(["should not be used"])
    chat = make_session(strict, db, client, embeddings, llm)
    chat.submit("zebra volcano saxophone")
    assert chat.wait_idle()
    turn = chat.snapshot()[0]
    assert (turn.status, turn.kind) == (DONE, NO_RESULT) and llm.calls == []


def test_model_that_finds_no_answer_gives_no_result(indexed, settings, db, client, embeddings):
    chat = make_session(settings, db, client, embeddings, FakeLLM(["NO_", "ANSWER"]))
    chat.submit("How long do cats sleep?")
    assert chat.wait_idle()
    turn = chat.snapshot()[0]
    assert (turn.kind, turn.text) == (NO_RESULT, "")


def test_no_documents_gives_no_knowledge(settings, db, client, embeddings):
    chat = make_session(settings, db, client, embeddings, FakeLLM(["x"]))
    chat.submit("anything")
    assert chat.wait_idle()
    assert chat.snapshot()[0].kind == NO_KNOWLEDGE


def test_errors_are_reported_without_killing_the_queue(indexed, settings, db, client, embeddings):
    class Broken:
        def __init__(self):
            self.n = 0

        def stream(self, messages):
            self.n += 1
            if self.n == 1:
                raise ConnectionError("Ollama is not running")
            if self.n == 2:
                raise ValueError("something odd")
            yield type("C", (), {"content": "Fine [S1]."})()

    chat = make_session(settings, db, client, embeddings, Broken())
    for q in ("cats sleep?", "cats eat?", "cats purr?"):
        chat.submit(q)
    assert chat.wait_idle()
    assert [t.kind for t in chat.snapshot()] == [NOT_READY, ERROR, ANSWER]


def test_follow_up_questions_see_the_earlier_answer(indexed, settings, db, client, embeddings):
    llm = FakeLLM(["Cats sleep most of the day [S1]."])
    chat = make_session(settings, db, client, embeddings, llm)
    chat.submit("How long do cats sleep?")
    assert chat.wait_idle()
    chat.submit("and kittens?")
    assert chat.wait_idle()
    second_prompt = llm.calls[1][1][1]
    assert "Earlier in this conversation" in second_prompt and "How long do cats sleep?" in second_prompt


def test_a_timing_line_is_logged_for_every_question(indexed, settings, db, client, embeddings):
    records = []

    class Catcher(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("app.jobs")
    handler, old_level = Catcher(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        chat = make_session(settings, db, client, embeddings, FakeLLM(["Cats sleep [S1]."]))
        chat.submit("How long do cats sleep?")
        assert chat.wait_idle()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    line = next(m for m in records if m.startswith("Timing:"))
    for part in ("search=", "first_word=", "writing=", "total=", "done", "1 passages", "model=qwen3.5:2b"):
        assert part in line


def test_a_page_nobody_is_looking_at_stops_wasting_time(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Never ", "finished."], release, block_before=1)
    chat = make_session(settings, db, client, embeddings, llm, abandon_after=0.4)
    chat.submit("How long do cats sleep?")
    assert wait_for(lambda: chat.snapshot()[0].text == "Never ")
    # nobody calls chat.touch(): the browser tab was closed
    assert wait_for(lambda: chat.snapshot()[0].status == STOPPED, timeout=3)
    release.set()
    assert chat.wait_idle()


def test_touching_keeps_a_slow_answer_alive(indexed, settings, db, client, embeddings):
    release = threading.Event()
    llm = GatedLLM(["Slow ", "answer [S1]."], release, block_before=1)
    chat = make_session(settings, db, client, embeddings, llm, abandon_after=0.5)
    chat.submit("How long do cats sleep?")
    for _ in range(12):  # about 1.2 seconds of the page staying open
        chat.touch()
        time.sleep(0.1)
    assert chat.snapshot()[0].status == RUNNING
    release.set()
    assert chat.wait_idle()
    assert chat.snapshot()[0].status == DONE


def test_blank_questions_are_ignored(settings, db, client):
    chat = ChatSession(settings, db, client)
    assert chat.submit("   ") is None and chat.snapshot() == []


def test_answers_can_be_saved_to_history_when_enabled(indexed, settings, db, client, embeddings):
    on = replace(settings, save_chat_history=True)
    chat = make_session(on, db, client, embeddings, FakeLLM(["Cats sleep [S1]."]))
    chat.submit("How long do cats sleep?")
    assert chat.wait_idle()
    assert db.clear_history() == 1
