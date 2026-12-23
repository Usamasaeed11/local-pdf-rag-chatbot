import math
import re
import sys
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.catalog import Database  # noqa: E402
from app.config import Settings  # noqa: E402
from app.index import open_client  # noqa: E402


class FakeEmbeddings:
    """Deterministic bag-of-words vectors so similar texts are close. No Ollama needed."""

    DIM = 128

    def __init__(self):
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(word.encode()) % self.DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.calls = []  # the messages of every question that reached the model

    def stream(self, messages):
        self.last_messages = messages
        self.calls.append(messages)
        for piece in self.pieces:
            yield SimpleNamespace(content=piece)


class GatedLLM:
    """A slow model. The first call waits for `release` after `block_before` pieces; later calls run freely."""

    def __init__(self, pieces, release, block_before=0, only_first_call=True):
        self.pieces = pieces
        self.release = release
        self.block_before = block_before
        self.only_first_call = only_first_call
        self.calls = []
        self.started = threading.Event()  # set when the model has begun the first call
        self.closed = threading.Event()  # set when the first call's stream was closed

    def stream(self, messages):
        self.calls.append(messages)
        blocking = len(self.calls) == 1 or not self.only_first_call
        if blocking:
            self.started.set()
        try:
            for i, piece in enumerate(self.pieces):
                if blocking and i == self.block_before:
                    self.release.wait(timeout=5)
                yield SimpleNamespace(content=piece)
        finally:
            if blocking:
                self.closed.set()


def make_pdf(path: Path, pages: list[str]) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=letter)
    for text in pages:
        y = 720
        for line in text.split("\n"):
            c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()


def make_blank_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=letter)
    c.rect(100, 100, 200, 200)
    c.showPage()
    c.save()


def make_encrypted_pdf(path: Path) -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    with open(path, "wb") as handle:
        writer.write(handle)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        documents_dir=tmp_path / "documents",
        chroma_dir=tmp_path / "chroma",
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        chunk_size=300,
        chunk_overlap=50,
        top_k=4,
        max_distance=0.8,
    )


@pytest.fixture
def db(settings):
    return Database(settings.db_path)


@pytest.fixture
def client(settings):
    return open_client(settings)


@pytest.fixture
def embeddings():
    return FakeEmbeddings()
