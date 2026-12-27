"""
test_ownership.py — Each visitor has their own library, checked on real Postgres.

Mocks can't show that one visitor is kept out of another's documents, because
the rule lives in SQL. These tests run the real migrations, routes and
searches; only the AI models are faked.

They need a local PostgreSQL server with pgvector and are skipped without one:

    TEST_DATABASE_URL=postgresql://postgres@localhost:5432/postgres pytest

A new database is created for the run and dropped afterwards. Nothing else on
the server is touched.
"""

import io
import os
import uuid
from unittest.mock import MagicMock

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import sessionmaker

SERVER_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not SERVER_URL, reason="TEST_DATABASE_URL is not set")

ALICE = {"X-Client-Id": "alice-0000-1111"}
BOB = {"X-Client-Id": "bob-2222-3333"}
SAMPLE = "sample-doc"


def _vector(value: str) -> list[float]:
    """Fake embedding: texts mentioning 'secret' sit next to every question."""
    return [1.0, 0.0 if "secret" in value.lower() else 0.5] + [0.0] * 382


@pytest.fixture(scope="module")
def database():
    """A freshly migrated database, holding one document from before ownership."""
    from app import config

    server = make_url(SERVER_URL)
    assert server.host in ("localhost", "127.0.0.1"), "These tests only run against a local server"
    name = f"datapulse_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(server, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))

    url = server.set(database=name)
    engine = create_engine(url)
    patcher = pytest.MonkeyPatch()
    settings = config.get_settings().model_copy(
        update={"database_url": url.render_as_string(hide_password=False)}
    )
    patcher.setattr(config, "get_settings", lambda: settings)
    alembic = Config()
    alembic.set_main_option("script_location", "alembic")
    try:
        command.upgrade(alembic, "e5b1c9d3f7a4")
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO documents (id, filename, file_type, char_count, chunk_count, vector_store) "
                "VALUES (:id, 'handbook.txt', 'text', 10, 1, 'pgvector')"), {"id": SAMPLE})
            conn.execute(text(
                "INSERT INTO document_chunks (id, document_id, filename, chunk_index, text, embedding) "
                "VALUES ('s0', :id, 'handbook.txt', 0, 'Annual leave is 21 days', CAST(:v AS vector))"),
                {"id": SAMPLE, "v": str(_vector("leave"))})
        command.upgrade(alembic, "head")
        yield engine, alembic
    finally:
        patcher.undo()
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def api(database, monkeypatch):
    from app.core import ingestion, rag_pipeline
    from app.db.database import get_db
    from app.main import app

    engine, _ = database
    Session = sessionmaker(bind=engine, autoflush=False)

    def session():
        with Session() as db:
            yield db

    groq = MagicMock()
    groq.chat.completions.create.return_value.choices[0].message.content = "An answer [1]."
    monkeypatch.setattr(ingestion, "SessionLocal", Session)
    monkeypatch.setattr(ingestion, "embed_batch", lambda chunks, on_progress: [_vector(c) for c in chunks])
    monkeypatch.setattr(rag_pipeline, "SessionLocal", Session)
    monkeypatch.setattr(rag_pipeline, "embed_query", lambda q: _vector("secret"))
    monkeypatch.setattr(rag_pipeline, "rerank_chunks", lambda q, chunks, k: (chunks[:k], False))
    monkeypatch.setattr(rag_pipeline, "_groq_client", lambda: groq)
    monkeypatch.setitem(app.dependency_overrides, get_db, session)
    yield TestClient(app)

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM query_history"))
        conn.execute(text("DELETE FROM documents WHERE NOT is_sample"))


def upload(api, who, filename="diary.txt", body="My secret plan is to open a bakery."):
    """Upload as someone; background tasks finish before TestClient returns."""
    job = api.post("/api/v1/ingest", files={"file": (filename, io.BytesIO(body.encode()))}, headers=who).json()
    done = api.get(f"/api/v1/ingest/{job['job_id']}", headers=who).json()
    assert done["status"] == "done", done
    return done["document_id"], job["job_id"]


def names(api, headers=None):
    return sorted(d["filename"] for d in api.get("/api/v1/documents", headers=headers).json()["documents"])


def ask(api, headers=None, **body):
    return api.post("/api/v1/query", json={"question": "What is the secret plan?", **body}, headers=headers)


def test_documents_from_before_become_samples(api):
    [doc] = api.get("/api/v1/documents").json()["documents"]
    assert doc["filename"] == "handbook.txt" and doc["is_sample"] is True


def test_uploads_are_listed_only_for_their_owner(api):
    upload(api, ALICE)
    assert names(api, ALICE) == ["diary.txt", "handbook.txt"]
    assert names(api, BOB) == ["handbook.txt"]
    assert names(api) == ["handbook.txt"]


def test_others_cannot_open_poll_or_delete_an_upload(api):
    doc_id, job_id = upload(api, ALICE)
    for url in (f"/api/v1/documents/{doc_id}", f"/api/v1/ingest/{job_id}"):
        assert api.get(url, headers=BOB).status_code == 404
        assert api.get(url, headers=ALICE).status_code == 200
    assert api.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert api.delete(f"/api/v1/documents/{doc_id}", headers=BOB).status_code == 404
    assert api.delete(f"/api/v1/documents/{doc_id}").status_code == 422
    assert "diary.txt" in names(api, ALICE)

    assert api.delete(f"/api/v1/documents/{doc_id}", headers=ALICE).status_code == 204
    assert names(api, ALICE) == ["handbook.txt"]


def test_samples_cannot_be_deleted(api):
    response = api.delete(f"/api/v1/documents/{SAMPLE}", headers=ALICE)
    assert response.status_code == 403
    assert names(api) == ["handbook.txt"]


@pytest.mark.parametrize("path", ["/api/v1/query", "/api/v1/query/stream"])
def test_questions_never_reach_other_peoples_documents(api, path):
    doc_id, _ = upload(api, ALICE)
    question = {"question": "What is the secret plan?"}

    assert "bakery" in api.post(path, json=question, headers=ALICE).text
    for headers in (BOB, None):
        everything = api.post(path, json=question, headers=headers)
        assert everything.status_code == 200
        assert "bakery" not in everything.text and "diary" not in everything.text
        # Naming the document directly doesn't help, alone or next to an allowed one
        assert api.post(path, json={**question, "document_ids": [doc_id]}, headers=headers).status_code == 404
        mixed = api.post(path, json={**question, "document_ids": [doc_id, SAMPLE]}, headers=headers)
        assert "bakery" not in mixed.text and "handbook" in mixed.text


def test_a_big_library_next_door_does_not_hide_a_small_one(api, database):
    """Hundreds of closer chunks belonging to Alice must not crowd out Bob's."""
    from app.core.vector_store import search_similar_chunks

    upload(api, ALICE, "archive.txt", "\n\n".join(f"Secret file number {i}. " + "Secret words. " * 30 for i in range(400)))
    doc_id, _ = upload(api, BOB, "recipe.txt", "Bread needs flour, water and salt.")
    engine, _ = database
    with engine.begin() as conn:
        assert conn.scalar(text("SELECT count(*) FROM document_chunks")) > 400

    # Push Postgres towards the approximate index, as it may choose on its own
    # once the table is large. The search has to stay exact regardless.
    with engine.begin() as conn, sessionmaker(bind=conn)() as db:
        db.execute(text("SET LOCAL enable_sort = off"))
        found = search_similar_chunks(db, query_embedding=_vector("secret"), document_ids=[doc_id])
    assert [c["filename"] for c in found] == ["recipe.txt"]

    sources = ask(api, BOB, document_ids=[doc_id]).json()["sources"]
    assert [s["filename"] for s in sources] == ["recipe.txt"]


def test_analytics_names_only_visible_documents(api):
    upload(api, ALICE)
    ask(api, ALICE)
    top = lambda who: {d["filename"] for d in api.get("/api/v1/analytics", headers=who).json()["top_documents"]}
    assert "diary.txt" in top(ALICE)
    assert "diary.txt" not in top(BOB) and "diary.txt" not in top(None)


def test_a_document_with_no_owner_is_visible_to_nobody(api, database):
    engine, _ = database
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO documents (id, filename, file_type, char_count, chunk_count, vector_store) "
            "VALUES ('orphan', 'orphan.txt', 'text', 1, 0, 'pgvector')"))
    assert "orphan.txt" not in names(api) + names(api, ALICE)


def test_downgrade_refuses_to_expose_private_documents(api, database):
    _, alembic = database
    upload(api, ALICE)
    with pytest.raises(RuntimeError, match="would become public"):
        command.downgrade(alembic, "e5b1c9d3f7a4")
    assert names(api, BOB) == ["handbook.txt"]
