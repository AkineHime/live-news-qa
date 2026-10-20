import time

import pytest
from fastapi.testclient import TestClient

from newstracker.app import create_app
from newstracker.config import Settings
from newstracker.store import Store


class FakeManager:
    def __init__(self, store):
        self.store = store
        self._transcriber = None
        self.stopped = []

    def start(self, source, pace_realtime=False):
        s = self.store.create_session(source)
        self.store.update_session(s.id, status="running", title="Test feed", is_live=1)
        self.store.add_segment(s.id, 0, 4, time.time(), "Breaking news: a bridge has reopened")
        return s.id

    def stop(self, sid):
        self.stopped.append(sid)

    def stop_all(self):
        pass

    def subscribe(self, fn):
        pass

    def unsubscribe(self, fn):
        pass


@pytest.fixture
def client():
    store = Store(":memory:")
    calls = []

    def llm(system, prompt):
        calls.append(prompt)
        return "A bridge reopened [00:00:00]."

    app = create_app(Settings(gemini_api_key=""), store=store, manager=FakeManager(store), llm=llm)
    with TestClient(app) as c:
        c.calls = calls
        yield c


def test_session_lifecycle_and_ask(client):
    assert client.get("/").status_code == 200
    s = client.post("/api/sessions", json={"source": "https://example.com/live"}).json()
    assert s["title"] == "Test feed" and s["status"] == "running"
    assert [x["id"] for x in client.get("/api/sessions").json()] == [s["id"]]

    segs = client.get(f"/api/sessions/{s['id']}/segments").json()
    assert segs[0]["text"].startswith("Breaking news")
    assert client.get(f"/api/sessions/{s['id']}/segments?since_id={segs[0]['id']}").json() == []
    assert client.get(f"/api/sessions/{s['id']}/search", params={"q": "bridge"}).json()

    r = client.post(f"/api/sessions/{s['id']}/ask", json={"question": "What reopened?"}).json()
    assert r["answer"] == "A bridge reopened [00:00:00]."
    assert "Breaking news" in client.calls[0]

    assert client.post(f"/api/sessions/{s['id']}/stop").json() == {"ok": True}
    assert client.delete(f"/api/sessions/{s['id']}").json() == {"ok": True}
    assert client.get(f"/api/sessions/{s['id']}").status_code == 404


def test_validation_and_missing_key():
    store = Store(":memory:")
    app = create_app(Settings(gemini_api_key=""), store=store, manager=FakeManager(store))
    with TestClient(app) as c:
        assert c.post("/api/sessions", json={"source": ""}).status_code == 422
        sid = c.post("/api/sessions", json={"source": "x"}).json()["id"]
        r = c.post(f"/api/sessions/{sid}/ask", json={"question": "hi"})
        assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
        assert c.get("/api/health").json()["gemini_configured"] is False


def test_interrupted_sessions_are_marked_stopped_on_startup():
    store = Store(":memory:")
    sid = store.create_session("old").id
    store.update_session(sid, status="running")
    create_app(Settings(), store=store, manager=FakeManager(store))
    assert store.get_session(sid).status == "stopped"
