import importlib
import sys

import pytest
from starlette.testclient import TestClient

from librarian.config import get_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Server app behind BearerAuth, on a throwaway bundle."""
    monkeypatch.setenv("BUNDLE_PATH", str(tmp_path / "bundle"))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    monkeypatch.setenv("DOCS_PATH", str(tmp_path / "docs"))
    get_settings.cache_clear()
    # the module builds its ops at import time, so it has to load under this env
    monkeypatch.delitem(sys.modules, "librarian.server", raising=False)
    server = importlib.import_module("librarian.server")
    app = server.BearerAuth(server.mcp.http_app(path="/mcp"), {"key": "test"})
    yield TestClient(app)
    get_settings.cache_clear()


def test_browser_requests_need_no_key(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/ui"
    assert client.get("/favicon.ico").status_code == 404


def test_api_still_needs_key(client):
    assert client.get("/api/graph").status_code == 401
    r = client.get("/api/graph", headers={"Authorization": "Bearer key"})
    assert r.status_code == 200


def test_new_routes_need_key(client):
    assert client.post("/api/delete", json={"path": "people/anna.md"}).status_code == 401
    assert client.post("/api/trace/delete", json={"id": 1}).status_code == 401


def test_trace_delete_removes_exactly_that_row(client):
    import librarian.server as server
    auth = {"Authorization": "Bearer key"}
    server.ops.fts.trace("2026-01-01T00:00:00", "test", "query", "first", "fts", "")
    server.ops.fts.trace("2026-01-01T00:00:01", "test", "query", "second", "fts", "")
    rows = client.get("/api/traces", headers=auth).json()
    first = next(r["id"] for r in rows if r["query"] == "first")
    r = client.post("/api/trace/delete", json={"id": first}, headers=auth)
    assert r.status_code == 200
    assert [r["query"] for r in client.get("/api/traces", headers=auth).json()] == ["second"]
    assert client.post("/api/trace/delete", json={"id": first},
                       headers=auth).status_code == 404


def test_malformed_delete_bodies_are_rejected(client):
    auth = {"Authorization": "Bearer key"}
    for bad in ("abc", True, 2**63):
        assert client.post("/api/trace/delete", json={"id": bad},
                           headers=auth).status_code == 400
    assert client.post("/api/delete", content=b"not json",
                       headers=auth).status_code == 400
