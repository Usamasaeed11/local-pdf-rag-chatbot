"""Talks to a tiny fake Ollama server with the real langchain-ollama client code.

This checks what is really sent to Ollama (keep-alive, thinking off, context size) and that pressing Stop
really closes the connection, so Ollama stops writing.
"""
import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.jobs import ChatSession, DONE, STOPPED
from app.models import warm_up_models
from app.sync import sync
from conftest import FakeEmbeddings, make_pdf


class FakeOllama:
    def __init__(self, pieces, delay=0.0):
        self.pieces = pieces
        self.delay = delay
        self.chat_payloads = []
        self.embed_payloads = []
        self.sent = 0
        self.disconnected = threading.Event()
        owner = self
        embedder = FakeEmbeddings()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, data):
                raw = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._json({"models": [{"name": "qwen3.5:2b"}, {"name": "nomic-embed-text:latest"}]})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/embed":
                    owner.embed_payloads.append(payload)
                    texts = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
                    self._json({"model": payload["model"], "embeddings": [embedder._vec(t) for t in texts]})
                    return
                owner.chat_payloads.append(payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()  # no length: the body ends when the connection closes
                try:
                    for piece in owner.pieces:
                        line = {"model": payload["model"], "message": {"role": "assistant", "content": piece}, "done": False}
                        self.wfile.write((json.dumps(line) + "\n").encode())
                        self.wfile.flush()
                        owner.sent += 1
                        time.sleep(owner.delay)
                    done = {"model": payload["model"], "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"}
                    self.wfile.write((json.dumps(done) + "\n").encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    owner.disconnected.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_ollama():
    servers = []

    def make(pieces, delay=0.0):
        server = FakeOllama(pieces, delay)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


@pytest.fixture
def wired(settings, db, client):
    def build(server):
        s = replace(settings, ollama_base_url=server.url, keep_alive_minutes=30)
        s.documents_dir.mkdir(exist_ok=True)
        make_pdf(s.documents_dir / "cats.pdf", ["Cats are small carnivorous mammals that sleep most of the day."])
        sync(s, FakeEmbeddings(), db=db, client=client)
        return s, ChatSession(s, db, client)

    return build


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_real_client_streams_an_answer_and_sends_the_right_options(fake_ollama, wired):
    server = fake_ollama(["Cats sleep ", "most of the day [S1]."])
    settings, chat = wired(server)

    chat.submit("How long do cats sleep?")
    assert chat.wait_idle(10)

    turn = chat.snapshot()[0]
    assert turn.status == DONE and turn.text == "Cats sleep most of the day [S1]."
    assert turn.sources == [{"number": 1, "source": "cats.pdf", "page": 1}]

    sent = server.chat_payloads[0]
    assert sent["model"] == "qwen3.5:2b"
    assert sent["keep_alive"] == 1800  # the models stay loaded for 30 minutes
    assert sent["think"] is False  # no hidden "thinking" time
    assert sent["options"]["num_ctx"] == 4096
    assert server.embed_payloads and server.embed_payloads[0]["keep_alive"] == 1800


def test_stop_really_closes_the_connection_to_ollama(fake_ollama, wired):
    server = fake_ollama([f"word{i} " for i in range(60)], delay=0.1)  # a slow, long answer
    settings, chat = wired(server)
    chat.submit("How long do cats sleep?")
    assert wait_for(lambda: len(chat.snapshot()[0].text) > 12)

    chat.stop()

    assert wait_for(lambda: chat.snapshot()[0].status == STOPPED)
    assert server.disconnected.wait(5), "Ollama was never told to stop"
    assert server.sent < 40  # it stopped long before the 60 words were written


def test_warm_up_loads_both_models_with_one_word(fake_ollama, wired):
    server = fake_ollama(["Hi"])
    settings, _ = wired(server)
    warm_up_models(settings)
    assert server.embed_payloads and server.chat_payloads
    assert server.chat_payloads[0]["options"]["num_predict"] == 1
