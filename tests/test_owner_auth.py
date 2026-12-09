"""Owner login, sessions, CSRF, WebSocket auth and agent/operator separation."""

import io
import json

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.core import owner_auth
from backend.app.core.auth import create_device_token
from backend.app.core.config import get_config
from backend.app.main import app
from tests.conftest import OWNER_PASSWORD, OWNER_USERNAME, TEST_ORIGIN, make_owner_client

# Routes reachable without an owner session. Everything else must answer 401.
PUBLIC_ROUTES = {
    ("GET", "/health"),
    ("POST", "/auth/login"),
    ("POST", "/api/devices/register"),  # agents: cluster secret, not a session
}
WS_HEADERS = {"origin": TEST_ORIGIN}


def _anon():
    owner_auth.login_limiter.reset()
    return TestClient(app, base_url="https://testserver")


def _concrete(path: str) -> str:
    return path.replace("{", "").replace("}", "")  # /api/tasks/{task_id} -> /api/tasks/task_id


def _flatten(routes):
    """All routes, including those inside included routers (FastAPI >= 0.13x wraps them lazily)."""
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            yield from _flatten(inner.routes)
        else:
            yield route


def _api_routes():
    for route in _flatten(app.routes):
        if isinstance(route, APIRoute):
            for method in route.methods - {"HEAD"}:
                yield method, route.path


def _ws(client, path="/ws/client", headers=None):
    """The test client opens ws:// and so drops the Secure cookie; a browser sends it over wss://."""
    headers = dict(WS_HEADERS if headers is None else headers)
    token = client.cookies.get(owner_auth.SESSION_COOKIE)
    if token:
        headers["cookie"] = f"{owner_auth.SESSION_COOKIE}={token}"
    return client.websocket_connect(path, headers=headers)


# --- REST access -------------------------------------------------------------

def test_every_operator_route_rejects_anonymous_requests():
    client = _anon()
    checked = []
    for method, path in _api_routes():
        if (method, path) in PUBLIC_ROUTES:
            continue
        resp = client.request(method, _concrete(path), json={})
        assert resp.status_code == 401, f"{method} {path} -> {resp.status_code}"
        checked.append(path)
    assert len(checked) >= 15, checked
    # The inventory must cover the operator surface named in the milestone.
    for expected in ("/api/devices", "/api/tasks", "/api/tasks/{task_id}/cancel", "/api/approvals/{approval_id}/resolve",
                     "/api/memory/facts", "/api/chat", "/api/models/select", "/auth/session", "/auth/logout"):
        assert expected in checked, expected


def test_docs_and_schema_are_not_exposed():
    client = _anon()
    for path in ("/docs", "/openapi.json", "/redoc"):
        assert client.get(path).status_code == 404


def test_health_stays_public():
    assert _anon().get("/health").json()["status"] == "healthy"


def test_authenticated_owner_can_read_operator_data(owner_client):
    for path in ("/api/devices", "/api/tasks", "/api/approvals/pending", "/api/memory/facts", "/auth/session"):
        assert owner_client.get(path).status_code == 200, path


# --- Login --------------------------------------------------------------------

def test_login_sets_hardened_cookie_and_returns_csrf_only():
    client, _ = make_owner_client(login=False)
    resp = client.post("/auth/login", json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD})
    assert resp.status_code == 200
    cookie = resp.headers["set-cookie"]
    assert cookie.startswith(f"{owner_auth.SESSION_COOKIE}=")
    lowered = cookie.lower()
    assert "httponly" in lowered and "secure" in lowered and "samesite=strict" in lowered and "max-age=" in lowered
    body = resp.json()
    assert set(body) == {"username", "csrf_token", "expires_at"}
    token = client.cookies.get(owner_auth.SESSION_COOKIE)
    assert token and token not in resp.text
    assert resp.headers["cache-control"] == "no-store"


def test_password_is_stored_only_as_scrypt_hash():
    make_owner_client(login=False)
    stored = owner_auth.get_owner()["password_hash"]
    assert stored.startswith("scrypt$") and OWNER_PASSWORD not in stored
    assert owner_auth.verify_password(OWNER_PASSWORD, stored)
    assert not owner_auth.verify_password("wrong", stored)


@pytest.mark.parametrize("username,password", [
    (OWNER_USERNAME, "wrong password!"),
    ("someone-else", OWNER_PASSWORD),
    ("", ""),
])
def test_invalid_login_is_rejected(username, password):
    client, _ = make_owner_client(login=False)
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 401
    assert owner_auth.SESSION_COOKIE not in resp.headers.get("set-cookie", "")
    assert client.get("/api/devices").status_code == 401


def test_repeated_failed_logins_are_rate_limited():
    client, _ = make_owner_client(login=False)
    bad = {"username": OWNER_USERNAME, "password": "not the password"}
    for _ in range(owner_auth.login_limiter.per_client):
        assert client.post("/auth/login", json=bad).status_code == 401
    blocked = client.post("/auth/login", json=bad)
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
    # Even the right password is refused while blocked.
    good = {"username": OWNER_USERNAME, "password": OWNER_PASSWORD}
    assert client.post("/auth/login", json=good).status_code == 429
    owner_auth.login_limiter.reset()


def test_login_from_foreign_origin_is_rejected():
    client, _ = make_owner_client(login=False)
    resp = client.post(
        "/auth/login",
        json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD},
        headers={"origin": "https://evil.example"},
    )
    assert resp.status_code == 403


def test_credentials_are_not_logged(caplog):
    client, _ = make_owner_client(login=False)
    with caplog.at_level("DEBUG"):
        client.post("/auth/login", json={"username": OWNER_USERNAME, "password": "leaky-secret-123"})
        client.post("/auth/login", json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD})
    assert "leaky-secret-123" not in caplog.text
    assert OWNER_PASSWORD not in caplog.text
    assert client.cookies.get(owner_auth.SESSION_COOKIE) not in caplog.text


# --- CSRF ---------------------------------------------------------------------

def test_state_change_without_csrf_token_is_rejected():
    client, csrf = make_owner_client()
    fact = {"key": "csrf_probe", "value": "x"}
    assert client.post("/api/memory/facts", json=fact).status_code == 403
    assert client.post("/api/memory/facts", json=fact, headers={"X-CSRF-Token": "forged"}).status_code == 403
    assert client.post(
        "/api/memory/facts", json=fact, headers={"X-CSRF-Token": csrf, "origin": "https://evil.example"}
    ).status_code == 403
    assert client.post("/api/memory/facts", json=fact, headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.post(
        "/api/memory/facts", json=fact, headers={"X-CSRF-Token": csrf, "origin": TEST_ORIGIN}
    ).status_code == 200


def test_csrf_token_from_another_session_is_rejected():
    _, other_csrf = make_owner_client()
    client, _ = make_owner_client()
    assert client.post("/api/memory/facts", json={"key": "k", "value": "v"},
                       headers={"X-CSRF-Token": other_csrf}).status_code == 403


# --- Logout and expiry ---------------------------------------------------------

def test_logout_invalidates_the_session_server_side():
    client, csrf = make_owner_client()
    stolen = client.cookies.get(owner_auth.SESSION_COOKIE)
    assert client.post("/auth/logout").status_code == 403  # CSRF applies to logout too
    resp = client.post("/auth/logout", headers={"X-CSRF-Token": csrf})
    assert resp.status_code == 200
    assert 'jarvis_session=""' in resp.headers["set-cookie"] or "max-age=0" in resp.headers["set-cookie"].lower()
    assert client.get("/auth/session").status_code == 401
    # Replaying the old cookie value does not work either.
    replay = _anon()
    replay.cookies.set(owner_auth.SESSION_COOKIE, stolen)
    assert replay.get("/api/devices").status_code == 401


def test_expired_session_is_rejected(monkeypatch):
    client, _ = make_owner_client()
    assert client.get("/auth/session").status_code == 200
    later = owner_auth._now() + get_config().session_ttl_hours * 3600 + 1
    monkeypatch.setattr(owner_auth, "_now", lambda: later)
    assert client.get("/auth/session").status_code == 401
    assert client.get("/api/tasks").status_code == 401


def test_set_password_signs_out_existing_sessions():
    client, _ = make_owner_client()
    owner_auth.set_owner_password(OWNER_USERNAME, OWNER_PASSWORD)
    assert client.get("/auth/session").status_code == 401


def test_owner_cli_sets_password_from_stdin(monkeypatch, capsys):
    from backend.app import owner_cli

    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    assert owner_cli.main(["set-password", "--password-stdin"]) == 2
    monkeypatch.setattr("sys.stdin", io.StringIO(OWNER_PASSWORD + "\n"))
    assert owner_cli.main(["set-password", "--username", OWNER_USERNAME, "--password-stdin"]) == 0
    assert owner_cli.main(["status"]) == 0
    assert OWNER_USERNAME in capsys.readouterr().out
    assert owner_auth.check_credentials(OWNER_USERNAME, OWNER_PASSWORD)


# --- Dashboard WebSocket -------------------------------------------------------

def _assert_ws_rejected(client, headers):
    with pytest.raises(WebSocketDisconnect) as exc:
        with _ws(client, headers=headers) as ws:
            ws.receive_text()
    assert exc.value.code == 1008


def test_dashboard_socket_requires_session():
    _assert_ws_rejected(_anon(), WS_HEADERS)


def test_dashboard_socket_rejects_bad_or_missing_origin():
    client, _ = make_owner_client()
    _assert_ws_rejected(client, {"origin": "https://evil.example"})
    _assert_ws_rejected(client, {})


def test_dashboard_socket_rejects_agent_token():
    client = _anon()
    token = create_device_token("agent-x", role="agent")
    _assert_ws_rejected(client, {**WS_HEADERS, "authorization": f"Bearer {token}"})
    client.cookies.set(owner_auth.SESSION_COOKIE, token)
    _assert_ws_rejected(client, WS_HEADERS)
    client.cookies.clear()


def test_dashboard_socket_gets_snapshot_and_is_closed_on_logout():
    client, csrf = make_owner_client()
    with _ws(client) as ws:
        assert json.loads(ws.receive_text())["type"] == "snapshot"
        assert client.post("/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 200
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
        assert exc.value.code == 4401


def test_dashboard_socket_is_closed_when_session_expires(monkeypatch):
    import asyncio

    from backend.app.router.registry import get_connection_manager

    client, _ = make_owner_client()
    with _ws(client) as ws:
        ws.receive_text()  # snapshot
        later = owner_auth._now() + get_config().session_ttl_hours * 3600 + 1
        monkeypatch.setattr(owner_auth, "_now", lambda: later)
        # What the lifespan watchdog does every few seconds (and every broadcast does first).
        asyncio.run(get_connection_manager().close_invalid_client_sessions(owner_auth.session_is_valid))
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
        assert exc.value.code == 4401


# --- Agent / operator credential separation -----------------------------------

def test_agent_token_never_grants_operator_access():
    token = create_device_token("agent-sep", role="agent")
    client = _anon()
    assert client.get("/api/devices", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    client.cookies.set(owner_auth.SESSION_COOKIE, token)
    assert client.get("/api/devices").status_code == 401
    assert client.post("/api/tasks", json={"title": "x"}, headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_owner_session_cannot_open_agent_socket_and_url_tokens_are_refused():
    client, _ = make_owner_client()
    with pytest.raises(WebSocketDisconnect):
        with _ws(client, "/ws/agent", {}) as ws:
            ws.receive_text()
    token = create_device_token("agent-url", role="agent")
    with pytest.raises(WebSocketDisconnect):
        with _anon().websocket_connect(f"/ws/agent?token={token}") as ws:
            ws.receive_text()


# --- Normal application flow (real server, real sockets) ---------------------

@pytest.fixture
def live_hub():
    """The hub on a real uvicorn server (one event loop, as in production)."""
    import socket
    import threading
    import time

    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield port
    server.should_exit = True
    thread.join(timeout=10)


def test_owner_sees_device_and_resolves_its_approval(live_hub, cluster_secret):
    import httpx
    from websockets.sync.client import connect

    base = f"http://127.0.0.1:{live_hub}"
    ws_base = f"ws://127.0.0.1:{live_hub}"
    owner_auth.login_limiter.reset()
    if owner_auth.get_owner() is None:
        owner_auth.set_owner_password(OWNER_USERNAME, OWNER_PASSWORD)

    # Operator signs in like the dashboard does (JSON body, Origin of the dashboard).
    http = httpx.Client(base_url=base, headers={"origin": TEST_ORIGIN}, timeout=10)
    login = http.post("/auth/login", json={"username": OWNER_USERNAME, "password": OWNER_PASSWORD})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]
    # The cookie is Secure (https in production); over this plain-http test socket send it by hand.
    session_cookie = login.cookies[owner_auth.SESSION_COOKIE]
    owner_headers = {"cookie": f"{owner_auth.SESSION_COOKIE}={session_cookie}", "X-CSRF-Token": csrf}

    # Agent registers with the cluster secret and connects with its JWT in a header.
    reg = http.post("/api/devices/register", json={
        "device_id": "flow-pc", "name": "Flow PC", "os_name": "EndeavourOS", "os_version": "rolling",
        "arch": "x86_64", "ip_address": "100.64.0.9", "cpu_cores": 8, "ram_total_mb": 16384,
        "disk_free_gb": 50.0, "capabilities": ["shell"], "cluster_secret": cluster_secret,
    })
    assert reg.status_code == 200
    agent_headers = {"Authorization": f"Bearer {reg.json()['auth_token']}"}
    assert http.get("/api/devices", headers=agent_headers).status_code == 401

    def recv(sock):
        return json.loads(sock.recv(timeout=5))

    with connect(f"{ws_base}/ws/client", additional_headers={**owner_headers, "origin": TEST_ORIGIN}) as dash:
        assert recv(dash)["type"] == "snapshot"
        with connect(f"{ws_base}/ws/agent", additional_headers=agent_headers) as agent_ws:
            assert recv(dash) == {"type": "device.status_changed", "device_id": "flow-pc", "status": "online"}
            agent_ws.send(json.dumps({
                "type": "device.heartbeat", "device_id": "flow-pc", "timestamp": 1.0,
                "metrics": {"cpu_percent": 3.0, "ram_used_mb": 900, "disk_free_gb": 49.0},
            }))
            assert recv(dash)["type"] == "device.telemetry"

            devices = http.get("/api/devices", headers=owner_headers).json()
            flow = next(d for d in devices if d["device_id"] == "flow-pc")
            assert flow["status"] == "online" and flow["ws_connected"] is True

            from backend.app.api import ws as ws_module
            if ws_module.db.get_task("task-flow") is None:
                ws_module.db.create_task("task-flow", "sess-flow", "flow task", assigned_device_id="flow-pc")
            agent_ws.send(json.dumps({
                "type": "approval.challenge", "approval_id": "appr-flow", "task_id": "task-flow",
                "action_type": "SHELL_COMMAND", "tool_name": "run_shell_command",
                "description": "restart a service", "payload": {"command": "systemctl --user restart foo"},
            }))
            challenge = recv(dash)
            assert challenge["type"] == "approval.challenge" and challenge["approval_id"] == "appr-flow"
            pending = http.get("/api/approvals/pending", headers=owner_headers).json()
            assert [a["approval_id"] for a in pending].count("appr-flow") == 1

            # Without the CSRF header the decision is refused; with it, it goes through.
            no_csrf = {"cookie": owner_headers["cookie"]}
            body = {"approval_id": "appr-flow", "approved": True}
            assert http.post("/api/approvals/appr-flow/resolve", json=body, headers=no_csrf).status_code == 403
            assert http.post("/api/approvals/appr-flow/resolve", json=body, headers=owner_headers).status_code == 200
            assert recv(dash)["type"] == "approval.resolved"
            assert recv(agent_ws) == {"type": "approval.resolved", "approval_id": "appr-flow", "approved": True}

        # Logout over HTTP closes the already-open dashboard socket.
        assert recv(dash) == {"type": "device.status_changed", "device_id": "flow-pc", "status": "offline"}
        assert http.post("/auth/logout", headers=owner_headers).status_code == 200
        from websockets.exceptions import ConnectionClosed
        with pytest.raises(ConnectionClosed) as closed:
            dash.recv(timeout=5)
        assert closed.value.rcvd.code == 4401

    # The logged-out cookie no longer opens a socket.
    from websockets.exceptions import InvalidStatus
    with pytest.raises(InvalidStatus):
        connect(f"{ws_base}/ws/client", additional_headers={**owner_headers, "origin": TEST_ORIGIN})
