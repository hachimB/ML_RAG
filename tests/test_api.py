"""API tests: in-memory SQLite + fake RAG -> no LLM, no Postgres (runs in CI)."""
import pytest
from fastapi.testclient import TestClient

import api
from storage import Storage


@pytest.fixture
def client(monkeypatch):
    storage = Storage("sqlite://")
    api.app.dependency_overrides[api.get_storage] = lambda: storage
    calls = []

    def fake_answer(q, history=None):
        calls.append({"question": q, "history": history})
        return {"answer": f"Answer to: {q} [1]",
                "sources": [{"n": 1, "title": "Book", "chapter": "Ch 1", "page_label": "12"}],
                "context": "SECRET BOOK TEXT", "retrieved": [{"book": "x"}], "queries": [q]}

    monkeypatch.setattr(api, "answer", fake_answer)
    api.app.state.answer_calls = calls
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def new_conv(client, user="alice"):
    return client.post("/conversations", headers={"X-User": user}).json()["id"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_full_conversation_flow(client):
    cid = new_conv(client)
    r = client.post(f"/conversations/{cid}/messages", json={"question": "What is dropout?"},
                    headers={"X-User": "alice"})
    assert r.status_code == 200
    body = r.json()
    assert body["content"] == "Answer to: What is dropout? [1]" and body["sources"][0]["page_label"] == "12"
    msgs = client.get(f"/conversations/{cid}/messages", headers={"X-User": "alice"}).json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    convs = client.get("/conversations", headers={"X-User": "alice"}).json()
    assert convs[0]["title"] == "What is dropout?"          # first question becomes the title


def test_history_is_passed_to_the_rag(client):
    # regression: the API loaded the history but called answer(question) -> follow-ups lost their context
    cid = new_conv(client)
    h = {"X-User": "alice"}
    client.post(f"/conversations/{cid}/messages", json={"question": "What is dropout?"}, headers=h)
    client.post(f"/conversations/{cid}/messages", json={"question": "And in PyTorch?"}, headers=h)
    calls = api.app.state.answer_calls
    assert calls[0]["history"] == []                       # first turn: no history
    assert [m["role"] for m in calls[1]["history"]] == ["user", "assistant"]
    assert calls[1]["history"][0]["content"] == "What is dropout?"
    assert set(calls[1]["history"][0]) == {"role", "content"}   # no ids/sources/dates sent to the LLM


def test_internal_data_never_leaks(client):
    cid = new_conv(client)
    r = client.post(f"/conversations/{cid}/messages", json={"question": "q"}, headers={"X-User": "alice"})
    assert "SECRET BOOK TEXT" not in r.text and "retrieved" not in r.json() and "context" not in r.json()


@pytest.mark.parametrize("question", ["", "x" * 1001])
def test_question_length_is_validated(client, question):
    cid = new_conv(client)
    r = client.post(f"/conversations/{cid}/messages", json={"question": question}, headers={"X-User": "alice"})
    assert r.status_code == 422


def test_blank_question_rejected(client):
    cid = new_conv(client)
    assert client.post(f"/conversations/{cid}/messages", json={"question": "   "},
                       headers={"X-User": "alice"}).status_code == 422


def test_users_are_isolated(client):
    cid = new_conv(client, "alice")
    bob = {"X-User": "bob"}
    assert client.get("/conversations", headers=bob).json() == []
    assert client.get(f"/conversations/{cid}/messages", headers=bob).status_code == 404
    assert client.post(f"/conversations/{cid}/messages", json={"question": "q"}, headers=bob).status_code == 404
    assert client.delete(f"/conversations/{cid}", headers=bob).status_code == 404   # bob cannot delete it


def test_delete_conversation_removes_messages(client):
    cid = new_conv(client)
    client.post(f"/conversations/{cid}/messages", json={"question": "q"}, headers={"X-User": "alice"})
    assert client.delete(f"/conversations/{cid}", headers={"X-User": "alice"}).status_code == 204
    assert client.get(f"/conversations/{cid}/messages", headers={"X-User": "alice"}).status_code == 404
    assert client.get("/conversations", headers={"X-User": "alice"}).json() == []


def test_pipeline_crash_returns_503_without_internals(client, monkeypatch):
    def boom(q):
        raise RuntimeError("password=hunter2 at /srv/secret/path")
    monkeypatch.setattr(api, "answer", boom)
    cid = new_conv(client)
    r = client.post(f"/conversations/{cid}/messages", json={"question": "q"}, headers={"X-User": "alice"})
    assert r.status_code == 503 and "hunter2" not in r.text and "/srv" not in r.text
    # nothing stored for a failed answer
    assert client.get(f"/conversations/{cid}/messages", headers={"X-User": "alice"}).json() == []
