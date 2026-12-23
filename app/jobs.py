"""Answers questions one at a time in the background.

The chat page only adds questions to a queue and shows what has been written so far. Because the answer is
written by a background worker (not by the page itself), sending another question never interrupts the current
answer, a new question waits its turn, and the Stop button can cancel the running answer on purpose.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field, replace

from app.catalog import Database
from app.config import Settings
from app.rag import (
    AnswerOutcome,
    cited_sources,
    clean_answer,
    is_connection_error,
    retrieve,
    stream_answer,
)

log = logging.getLogger(__name__)

# status of a turn
QUEUED, RUNNING, DONE, STOPPED = "queued", "running", "done", "stopped"
# what kind of result a finished turn holds
ANSWER, NO_RESULT, ERROR, NOT_READY, NO_KNOWLEDGE = "answer", "no_result", "error", "not_ready", "no_knowledge"
# what a running turn is doing
SEARCHING, WRITING = "searching", "writing"

ABANDON_AFTER_SECONDS = 30  # nobody has looked at the page for this long (closed or reloaded): stop wasting time


@dataclass
class Turn:
    """One question and its answer."""

    id: int
    question: str
    status: str = QUEUED
    kind: str = ANSWER
    phase: str = SEARCHING
    text: str = ""  # the answer as written so far (may still contain [S1] tags)
    sources: list[dict] = field(default_factory=list)


class ChatSession:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        client,
        *,
        gate: threading.Lock | None = None,
        embeddings=None,
        llm=None,
        abandon_after: float = ABANDON_AFTER_SECONDS,
    ):
        self.settings = settings
        self.db = db
        self.client = client
        self.embeddings = embeddings
        self.llm = llm
        self.abandon_after = abandon_after
        self._gate = gate or threading.Lock()  # shared by all sessions: Ollama answers one question at a time
        self._lock = threading.RLock()
        self._turns: list[Turn] = []
        self._next_id = 1
        self._stopped: set[int] = set()
        self._worker: threading.Thread | None = None
        self._last_seen = time.monotonic()

    # ------------------------------------------------------------------ used by the page
    def submit(self, question: str) -> Turn | None:
        """Add a question to the queue and return immediately."""
        question = question.strip()
        if not question:
            return None
        with self._lock:
            turn = Turn(self._next_id, question)
            self._next_id += 1
            self._turns.append(turn)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="chat-worker", daemon=True)
                self._worker.start()
        return turn

    def stop(self) -> None:
        """Stop the answer that is being written now. Questions waiting in the queue carry on."""
        with self._lock:
            for turn in self._turns:
                if turn.status == RUNNING:
                    self._stopped.add(turn.id)

    def clear(self) -> None:
        """New chat: stop the running answer and forget the whole conversation."""
        with self._lock:
            for turn in self._turns:
                if turn.status == RUNNING:
                    self._stopped.add(turn.id)
            self._turns = []

    def touch(self) -> None:
        """The page is still open. Called every time the page draws."""
        self._last_seen = time.monotonic()

    def snapshot(self) -> list[Turn]:
        with self._lock:
            return [replace(t, sources=list(t.sources)) for t in self._turns]

    def busy(self) -> bool:
        with self._lock:
            return any(t.status in (QUEUED, RUNNING) for t in self._turns)

    def waiting(self) -> int:
        with self._lock:
            return sum(1 for t in self._turns if t.status == QUEUED)

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Block until everything is answered. Used by tests."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not self.busy():
                return True
            time.sleep(0.02)
        return not self.busy()

    # ------------------------------------------------------------------ the background worker
    def _run(self) -> None:
        while True:
            with self._lock:
                turn = next((t for t in self._turns if t.status == QUEUED), None)
                if turn is None:
                    self._worker = None
                    return
                turn.status = RUNNING
                turn.phase = SEARCHING
            try:
                with self._gate:
                    self._process(turn)
            except Exception:  # noqa: BLE001 - the worker must never die silently
                log.exception("Unexpected error while answering")
                self._finish(turn, DONE, ERROR)

    def _abandoned(self) -> bool:
        return time.monotonic() - self._last_seen > self.abandon_after

    def _should_stop(self, turn: Turn) -> bool:
        return turn.id in self._stopped or self._abandoned()

    def _finish(self, turn: Turn, status: str, kind: str | None = None, **changes) -> None:
        with self._lock:
            turn.status = status
            if kind is not None:
                turn.kind = kind
            for name, value in changes.items():
                setattr(turn, name, value)

    def _history_before(self, turn: Turn) -> list[dict]:
        history: list[dict] = []
        with self._lock:
            for earlier in self._turns:
                if earlier.id >= turn.id:
                    break
                if earlier.status == DONE and earlier.kind == ANSWER and earlier.text:
                    history.append({"role": "user", "content": earlier.question})
                    history.append({"role": "assistant", "content": clean_answer(earlier.text)})
        return history

    def _log_timing(self, turn, t_start, t_search, t_first, status, passages=0) -> None:
        now = time.perf_counter()
        first = "n/a" if t_first is None else f"{t_first - t_start:.2f}s"
        written = "n/a" if t_first is None else f"{now - t_first:.2f}s"
        log.info(
            "Timing: search=%.2fs first_word=%s writing=%s total=%.2fs | %s, %d passages, %d chars | model=%s",
            (t_search or now) - t_start, first, written, now - t_start,
            status, passages, len(turn.text), self.settings.llm_model,
        )

    def _process(self, turn: Turn) -> None:
        t_start = time.perf_counter()
        history = self._history_before(turn)

        if self._should_stop(turn):
            self._finish(turn, STOPPED)
            return

        try:
            found = retrieve(turn.question, history, self.settings, self.db, self.client, self.embeddings)
        except Exception as exc:  # noqa: BLE001
            self._fail(turn, exc, t_start)
            return
        t_search = time.perf_counter()

        if self._should_stop(turn):
            self._finish(turn, STOPPED)
            self._log_timing(turn, t_start, t_search, None, "stopped")
            return
        if not found.has_index:
            self._finish(turn, DONE, NO_KNOWLEDGE)
            self._log_timing(turn, t_start, t_search, None, "no_knowledge")
            return
        if not found.passages:
            self._finish(turn, DONE, NO_RESULT)
            self._log_timing(turn, t_start, t_search, None, "no_result")
            return

        with self._lock:
            turn.phase = WRITING

        outcome = AnswerOutcome()
        pieces: queue.Queue = queue.Queue()
        abandon = threading.Event()

        def produce() -> None:
            generator = stream_answer(turn.question, found.passages, history, self.settings, outcome, llm=self.llm)
            try:
                for piece in generator:
                    if abandon.is_set():
                        break
                    pieces.put(("piece", piece))
                pieces.put(("end", None))
            except Exception as exc:  # noqa: BLE001
                pieces.put(("error", exc))
            finally:
                generator.close()  # closing the stream tells Ollama to stop writing

        producer = threading.Thread(target=produce, name="chat-producer", daemon=True)
        producer.start()

        t_first: float | None = None
        stopped = False
        while True:
            try:
                kind, value = pieces.get(timeout=0.1)
            except queue.Empty:
                if self._should_stop(turn):
                    stopped = True
                    break
                continue
            if self._should_stop(turn):
                stopped = True
                break
            if kind == "piece":
                if t_first is None:
                    t_first = time.perf_counter()
                with self._lock:
                    turn.text += value
            elif kind == "error":
                abandon.set()
                self._fail(turn, value, t_start)
                return
            else:  # "end"
                break

        if stopped:
            abandon.set()
            self._finish(turn, STOPPED)  # the page shows "Stopped" at once ...
            self._log_timing(turn, t_start, t_search, t_first, "stopped", len(found.passages))
            producer.join(timeout=2)  # ... while Ollama gets a moment to hear that we stopped
            return

        if outcome.no_answer or not outcome.text.strip():
            self._finish(turn, DONE, NO_RESULT, text="")
            self._log_timing(turn, t_start, t_search, t_first, "no_result", len(found.passages))
            return

        sources = cited_sources(outcome.text, found.passages)
        self._finish(turn, DONE, ANSWER, text=outcome.text, sources=sources)
        if self.settings.save_chat_history:
            self.db.add_history(turn.question, outcome.text, sources)
        self._log_timing(turn, t_start, t_search, t_first, "done", len(found.passages))

    def _fail(self, turn: Turn, exc: BaseException, t_start: float) -> None:
        kind = NOT_READY if is_connection_error(exc) else ERROR
        log.error("Answering failed (%s): %s", kind, exc, exc_info=exc)
        self._finish(turn, DONE, kind)
        self._log_timing(turn, t_start, None, None, kind)
