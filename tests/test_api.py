"""HTTP API: auth, RBAC over HTTP, chat, streaming, approvals, health, hardening."""

import json

import pytest
from fastapi.testclient import TestClient

from biosentinel.api.app import create_app
from biosentinel.auth.rbac import Role
from biosentinel.auth.security import UserService
from biosentinel.bootstrap import build_container
from biosentinel.config import Settings
from biosentinel.llm.types import ChatResponse, ToolCall
from tests.fakes import FakeLLM

PW = "correct-horse-battery"


@pytest.fixture
def setup(tmp_path):
    llm = FakeLLM()
    st = Settings(
        _env_file=None,
        env="test",
        database_url="sqlite://",
        jwt_secret="t" * 40,
        index_path=str(tmp_path / "noindex"),
        rate_limit_per_minute=5,
    )
    c = build_container(st, llm=llm)
    with c.db.session() as s:
        for name, role in [
            ("officer", Role.OFFICER),
            ("officer2", Role.OFFICER),
            ("supervisor", Role.SUPERVISOR),
            ("admin", Role.ADMIN),
        ]:
            UserService(s).create(name, PW, role)
    client = TestClient(create_app(c), raise_server_exceptions=False)

    def login(name):
        r = client.post("/auth/token", data={"username": name, "password": PW})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return client, login, llm


def test_health_and_security_headers(setup):
    client, _, _ = setup
    r = client.get("/healthz")
    assert r.status_code == 200 and r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/readyz").json()["status"] == "ready"


def test_login_failures_are_generic(setup):
    client, _, _ = setup
    r1 = client.post("/auth/token", data={"username": "officer", "password": "wrong-pass-123"})
    r2 = client.post("/auth/token", data={"username": "ghost", "password": "wrong-pass-123"})
    assert r1.status_code == r2.status_code == 401
    assert r1.json() == r2.json()


def test_login_rate_limited(setup):
    client, _, _ = setup
    codes = [
        client.post(
            "/auth/token", data={"username": "officer", "password": "nope-nope-1"}
        ).status_code
        for _ in range(12)
    ]
    assert codes[-1] == 429


@pytest.mark.parametrize(
    "hdr", [{}, {"Authorization": "Bearer garbage"}, {"Authorization": "Basic abc"}]
)
def test_requires_valid_token(setup, hdr):
    client, _, _ = setup
    assert client.get("/me", headers=hdr).status_code == 401


def test_me(setup):
    client, login, _ = setup
    body = client.get("/me", headers=login("supervisor")).json()
    assert body["role"] == "supervisor" and "hold:approve" in body["permissions"]


def test_case_isolation_over_http(setup):
    client, login, _ = setup
    off, off2 = login("officer"), login("officer2")
    cid = client.post("/cases", json={"title": "Grain"}, headers=off).json()["id"]
    assert client.get(f"/cases/{cid}/messages", headers=off2).status_code == 404
    assert (
        client.post(f"/cases/{cid}/messages", json={"content": "hi"}, headers=off2).status_code
        == 404
    )
    assert [c["id"] for c in client.get("/cases", headers=off).json()] == [cid]
    assert client.get("/cases", headers=off2).json() == []


def test_chat_round_trip_and_history(setup):
    client, login, llm = setup
    llm.script = [ChatResponse(content="BICON is the import conditions database.")]
    h = login("officer")
    cid = client.post("/cases", json={"title": "x"}, headers=h).json()["id"]
    r = client.post(f"/cases/{cid}/messages", json={"content": "what is BICON"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["trace_id"]
    msgs = client.get(f"/cases/{cid}/messages", headers=h).json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]


def test_stream_endpoint(setup):
    client, login, llm = setup
    llm.script = [ChatResponse(content="One. Two.")]
    h = login("officer")
    cid = client.post("/cases", json={"title": "x"}, headers=h).json()["id"]
    with client.stream(
        "POST", f"/cases/{cid}/messages/stream", json={"content": "what is BICON"}, headers=h
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    assert events[0]["type"] == "status" and events[-1]["type"] == "final"


def test_chat_rate_limited(setup):
    client, login, llm = setup
    h = login("officer")
    cid = client.post("/cases", json={"title": "x"}, headers=h).json()["id"]
    codes = [
        client.post(f"/cases/{cid}/messages", json={"content": "hi"}, headers=h).status_code
        for _ in range(6)
    ]
    assert codes[:5] == [200] * 5 and codes[5] == 429


def test_full_approval_flow_over_http(setup):
    client, login, llm = setup
    llm.script = [
        ChatResponse(
            tool_calls=[
                ToolCall(
                    id="1",
                    name="create_hold_request",
                    arguments=json.dumps(
                        {"container_id": "CSQU3054383", "reason": "Live khapra larvae in grain"}
                    ),
                )
            ]
        ),
        ChatResponse(content="Draft created, PENDING supervisor approval."),
    ]
    off, sup, adm = login("officer"), login("supervisor"), login("admin")
    cid = client.post("/cases", json={"title": "x"}, headers=off).json()["id"]
    ans = client.post(
        f"/cases/{cid}/messages", json={"content": "hold container CSQU3054383"}, headers=off
    ).json()
    rid = ans["pending_requests"][0]

    assert client.get("/approvals", headers=off).status_code == 403
    assert client.post(f"/approvals/{rid}/approve", json={}, headers=off).status_code == 403
    assert client.post(f"/approvals/{rid}/approve", json={}, headers=adm).status_code == 403
    assert [r["id"] for r in client.get("/approvals", headers=sup).json()] == [rid]
    r = client.post(f"/approvals/{rid}/approve", json={"note": "ok"}, headers=sup)
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert client.post(f"/approvals/{rid}/reject", json={}, headers=sup).status_code == 409
    assert client.get(f"/approvals/{rid}", headers=off).json()["status"] == "approved"
    assert client.get("/audit/verify", headers=sup).json() == {"ok": True, "first_bad_row": None}
    assert client.get("/audit/verify", headers=off).status_code == 403


def test_traces_endpoint_restricted(setup):
    client, login, _ = setup
    assert client.get("/traces", headers=login("officer")).status_code == 403
    assert client.get("/traces", headers=login("supervisor")).status_code == 200


def test_input_validation(setup):
    client, login, _ = setup
    h = login("officer")
    assert client.post("/cases", json={"title": ""}, headers=h).status_code == 422
    cid = client.post("/cases", json={"title": "x"}, headers=h).json()["id"]
    assert client.post(f"/cases/{cid}/messages", json={"content": ""}, headers=h).status_code == 422
    r = client.post(f"/cases/{cid}/messages", json={"content": "x" * 5000}, headers=h)
    assert r.json()["status"] == "blocked"


def test_prod_settings_refuse_insecure_config():
    with pytest.raises(ValueError, match="JWT_SECRET"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret="change-me",
            agentaus_api_key="k",
            database_url="postgresql://x",
        )
    with pytest.raises(ValueError, match="Postgres"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret="s" * 40,
            agentaus_api_key="k",
            database_url="sqlite:///x.db",
        )
    with pytest.raises(ValueError, match="AGENTAUS_API_KEY"):
        Settings(
            _env_file=None,
            env="prod",
            jwt_secret="s" * 40,
            agentaus_api_key="",
            database_url="postgresql://x",
        )


def test_secrets_not_in_repr():
    st = Settings(_env_file=None, agentaus_api_key="super-secret-key", jwt_secret="j" * 40)
    assert "super-secret-key" not in repr(st) and "jjjj" not in repr(st)
