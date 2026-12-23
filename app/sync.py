"""Keeps the search index in step with the PDFs in the documents folder.

New PDFs are indexed, changed PDFs are re-indexed, removed PDFs are removed, unchanged PDFs are skipped.
If the embedding model or chunk settings change, a brand-new index is built next to the old one and
only replaces it once it is complete, so a failed rebuild never leaves you without a working index.

Command line:
    python -m app.sync                 update the index from the documents folder
    python -m app.sync --rebuild       build a fresh index and swap it in when finished
    python -m app.sync --status        show the state of every PDF
    python -m app.sync --clear-history delete saved chat history
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):  # allow `python app/sync.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.catalog import Database, IndexInfo
from app.config import Settings, get_settings
from app.documents import READY, chunk_pages, extract_pdf, file_sha256
from app.health import check_ollama
from app.index import (
    COLLECTION_PREFIX,
    add_chunks,
    collection_exists,
    delete_source,
    drop_old_collections,
    get_collection,
    open_client,
)
from app.logging_setup import setup_logging

log = logging.getLogger(__name__)


class SyncAborted(RuntimeError):
    """The update could not finish (for example Ollama stopped). The previous index is kept."""


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    rebuilt: bool = False
    collection: str = ""

    def summary(self) -> str:
        parts = [
            f"{len(self.added)} added",
            f"{len(self.updated)} updated",
            f"{len(self.removed)} removed",
            f"{len(self.unchanged)} unchanged",
        ]
        text = ", ".join(parts)
        if self.failed:
            details = "; ".join(f"{name} ({reason})" for name, reason in self.failed)
            text += f", {len(self.failed)} could not be indexed: {details}"
        if self.rebuilt:
            text = "full rebuild - " + text
        return text


def scan_folder(settings: Settings) -> dict[str, Path]:
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    return {
        p.name: p
        for p in sorted(settings.documents_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".pdf"
    }


def needs_sync(settings: Settings, db: Database) -> bool:
    """Cheap check (no hashing): has anything in the folder changed since the last sync?"""
    files = scan_folder(settings)
    info = db.get_index_info()
    if info is None:
        return bool(files)
    if info.signature != settings.index_signature:
        return True
    known = db.documents(info.collection)
    if set(known) != set(files):
        return True
    for name, path in files.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (known[name].size, known[name].mtime_ns):
            return True
    return False


def _embed(embeddings, texts: list[str], batch_size: int) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(texts[start : start + batch_size]))
    return vectors


def sync(
    settings: Settings,
    embeddings=None,
    *,
    rebuild: bool = False,
    db: Database | None = None,
    client=None,
) -> SyncReport:
    db = db or Database(settings.db_path)
    client = client or open_client(settings)
    if embeddings is None:
        from app.models import make_embeddings

        embeddings = make_embeddings(settings)

    files = scan_folder(settings)
    info = db.get_index_info()
    signature = settings.index_signature
    fresh = (
        rebuild
        or info is None
        or info.signature != signature
        or not collection_exists(client, info.collection)
    )

    if fresh:
        target = f"{COLLECTION_PREFIX}{signature}-{int(time.time())}-{uuid.uuid4().hex[:4]}"
        known: dict = {}
        log.info("Building a new index (%s).", "rebuild requested" if rebuild else "first run or settings changed")
    else:
        target = info.collection  # type: ignore[union-attr]
        known = db.documents(target)

    collection = get_collection(client, target, create=True)
    report = SyncReport(rebuilt=fresh, collection=target)

    try:
        for name in sorted(set(known) - set(files)):
            delete_source(collection, name)
            db.delete_document(target, name)
            report.removed.append(name)
            log.info("Removed from index: %s", name)

        for name, path in files.items():
            stat = path.stat()
            row = known.get(name)
            if row and (row.size, row.mtime_ns) == (stat.st_size, stat.st_mtime_ns):
                report.unchanged.append(name)
                continue

            sha = file_sha256(path)
            if row and row.sha256 == sha:  # touched but not changed
                db.upsert_document(
                    target, name, sha256=sha, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    pages=row.pages, chunks=row.chunks, status=row.status, message=row.message,
                )
                report.unchanged.append(name)
                continue

            result = extract_pdf(path, settings)
            if result.status != READY:
                if row:
                    delete_source(collection, name)  # never keep an outdated version searchable
                db.upsert_document(
                    target, name, sha256=sha, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    pages=result.page_count, status=result.status, message=result.message,
                )
                report.failed.append((name, result.message))
                log.warning("Could not index %s: %s", name, result.message)
                continue

            chunks = chunk_pages(result.pages, sha, settings)
            try:
                vectors = _embed(embeddings, [c.page_content for c in chunks], settings.embed_batch_size)
            except Exception as exc:  # noqa: BLE001
                raise SyncAborted(f"Embedding failed for {name}: {exc}") from exc

            delete_source(collection, name)  # old version goes only after the new one is ready
            add_chunks(collection, chunks, vectors)
            db.upsert_document(
                target, name, sha256=sha, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                pages=result.page_count, chunks=len(chunks), status=READY,
            )
            (report.updated if row else report.added).append(name)
            log.info("Indexed %s (%d pages, %d chunks)", name, result.page_count, len(chunks))
    except Exception as exc:
        if fresh:  # throw away the half-built index; the old one stays active
            try:
                client.delete_collection(target)
            except Exception:  # noqa: BLE001
                pass
            db.delete_collection_rows(target)
        if isinstance(exc, SyncAborted):
            raise
        raise SyncAborted(str(exc)) from exc

    if fresh:
        ready = len(files) - len(report.failed)
        keep_old = info is not None and bool(files) and ready == 0
        if keep_old:
            client.delete_collection(target)
            db.delete_collection_rows(target)
            log.warning("No PDF could be indexed; keeping the previous index.")
            return report
        db.set_index_info(IndexInfo(collection=target, signature=signature, embed_model=settings.embed_model))
        old = info.collection if info else None
        for dropped in drop_old_collections(client, keep=target):
            log.info("Removed old index: %s", dropped)
        if old and old != target:
            db.delete_collection_rows(old)

    log.info("Sync finished: %s", report.summary())
    return report


def _print_status(settings: Settings, db: Database) -> None:
    info = db.get_index_info()
    if info is None:
        print("No index yet. Add PDFs to the documents folder and run: python -m app.sync")
        return
    rows = db.documents(info.collection)
    print(f"Embedding model of the index: {info.embed_model}")
    print(f"Documents folder: {settings.documents_dir}")
    if not rows:
        print("No documents indexed.")
    for row in rows.values():
        detail = f" - {row.message}" if row.message else ""
        print(f"  {row.status:<10} {row.filename}  ({row.pages} pages, {row.chunks} chunks){detail}")
    if needs_sync(settings, db):
        print("The folder has changes that are not indexed yet. Run: python -m app.sync")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync the PDFs in the documents folder with the search index.")
    parser.add_argument("--rebuild", action="store_true", help="build a fresh index and swap it in when finished")
    parser.add_argument("--status", action="store_true", help="show the state of every PDF")
    parser.add_argument("--clear-history", action="store_true", help="delete saved chat history")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings)
    db = Database(settings.db_path)

    if args.clear_history:
        print(f"Deleted {db.clear_history()} saved chat entries.")
        return 0
    if args.status:
        _print_status(settings, db)
        return 0

    health = check_ollama(settings)
    if not health.ok:
        print(health.detail)
        return 1
    try:
        report = sync(settings, rebuild=args.rebuild, db=db)
    except SyncAborted as exc:
        print(f"Sync stopped: {exc}\nThe previous index (if any) was kept.")
        return 1
    print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
