import os

import pytest

from app.documents import FAILED, NEEDS_OCR
from app.index import collection_names, get_collection
from app.sync import SyncAborted, needs_sync, scan_folder, sync
from conftest import make_blank_pdf, make_encrypted_pdf, make_pdf

CATS = ["Cats are small carnivorous mammals.\nCats sleep for most of the day and love warm places."]
RAIN = ["Rainforests receive heavy rainfall every year.\nTropical rainforests hold most of the planet's species."]


def active_collection(settings, db, client):
    return get_collection(client, db.get_index_info().collection)


def sources(col):
    return {m["source"] for m in col.get(include=["metadatas"])["metadatas"]}


def test_first_sync_indexes_pdfs(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    make_pdf(settings.documents_dir / "rain.pdf", RAIN)

    report = sync(settings, embeddings, db=db, client=client)

    assert sorted(report.added) == ["cats.pdf", "rain.pdf"]
    assert sources(active_collection(settings, db, client)) == {"cats.pdf", "rain.pdf"}
    assert all(r.status == "ready" for r in db.documents(db.get_index_info().collection).values())


def test_second_sync_changes_nothing(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    sync(settings, embeddings, db=db, client=client)
    calls = embeddings.calls

    assert not needs_sync(settings, db)
    report = sync(settings, embeddings, db=db, client=client)

    assert report.unchanged == ["cats.pdf"] and not report.added and not report.updated
    assert embeddings.calls == calls  # nothing was re-embedded


def test_changed_pdf_replaces_old_chunks(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    path = settings.documents_dir / "policy.pdf"
    make_pdf(path, ["Leave policy: employees get ten vacation days."])
    sync(settings, embeddings, db=db, client=client)

    make_pdf(path, ["Leave policy: employees get twenty vacation days."])
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert needs_sync(settings, db)
    report = sync(settings, embeddings, db=db, client=client)

    assert report.updated == ["policy.pdf"]
    texts = " ".join(active_collection(settings, db, client).get()["documents"])
    assert "twenty" in texts and "ten vacation" not in texts


def test_removed_pdf_is_removed_from_index(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    make_pdf(settings.documents_dir / "rain.pdf", RAIN)
    sync(settings, embeddings, db=db, client=client)

    (settings.documents_dir / "cats.pdf").unlink()
    assert needs_sync(settings, db)
    report = sync(settings, embeddings, db=db, client=client)

    assert report.removed == ["cats.pdf"]
    assert sources(active_collection(settings, db, client)) == {"rain.pdf"}
    assert "cats.pdf" not in db.documents(db.get_index_info().collection)


def test_unreadable_pdfs_get_a_clear_status(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "good.pdf", CATS)
    make_blank_pdf(settings.documents_dir / "scan.pdf")
    make_encrypted_pdf(settings.documents_dir / "locked.pdf")
    (settings.documents_dir / "fake.pdf").write_text("this is not a pdf")

    report = sync(settings, embeddings, db=db, client=client)

    rows = db.documents(db.get_index_info().collection)
    assert rows["good.pdf"].status == "ready"
    assert rows["scan.pdf"].status == NEEDS_OCR
    assert rows["locked.pdf"].status == FAILED and "password" in rows["locked.pdf"].message
    assert rows["fake.pdf"].status == FAILED
    assert len(report.failed) == 3
    assert sources(active_collection(settings, db, client)) == {"good.pdf"}


def test_changing_embedding_model_builds_new_index_and_swaps(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    sync(settings, embeddings, db=db, client=client)
    first = db.get_index_info().collection

    from dataclasses import replace

    new_settings = replace(settings, embed_model="another-model")
    report = sync(new_settings, embeddings, db=db, client=client)

    info = db.get_index_info()
    assert report.rebuilt and info.collection != first
    assert info.embed_model == "another-model"
    assert collection_names(client) == [info.collection]  # old index removed after the swap


def test_failed_rebuild_keeps_old_index(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    sync(settings, embeddings, db=db, client=client)
    old = db.get_index_info()

    class BrokenEmbeddings:
        def embed_documents(self, texts):
            raise ConnectionError("Ollama stopped")

    with pytest.raises(SyncAborted):
        sync(settings, BrokenEmbeddings(), rebuild=True, db=db, client=client)

    assert db.get_index_info() == old
    assert collection_names(client) == [old.collection]
    assert sources(active_collection(settings, db, client)) == {"cats.pdf"}


def test_rebuild_requested_by_owner_swaps_index(settings, db, client, embeddings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "cats.pdf", CATS)
    sync(settings, embeddings, db=db, client=client)
    first = db.get_index_info().collection

    sync(settings, embeddings, rebuild=True, db=db, client=client)

    info = db.get_index_info()
    assert info.collection != first and collection_names(client) == [info.collection]


def test_size_limit_skips_large_files(settings, db, client, embeddings):
    from dataclasses import replace

    small = replace(settings, max_pdf_mb=0)
    small.documents_dir.mkdir()
    make_pdf(small.documents_dir / "cats.pdf", CATS)
    report = sync(small, embeddings, db=db, client=client)
    assert report.failed and "limit" in report.failed[0][1]


def test_scan_folder_only_lists_pdfs(settings):
    settings.documents_dir.mkdir()
    make_pdf(settings.documents_dir / "a.PDF", CATS)
    (settings.documents_dir / "notes.txt").write_text("x")
    assert list(scan_folder(settings)) == ["a.PDF"]
