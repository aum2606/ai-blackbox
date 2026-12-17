import logging
from pathlib import Path

import pytest
from blackbox_api.access import check_startup, is_loopback
from blackbox_api.app import app_from_env, create_app
from fastapi.testclient import TestClient
from sqlalchemy import Engine

TOKEN = "s3cret-token-value"  # noqa: S105 - test value


@pytest.fixture
def client(engine: Engine, artifact_root: Path) -> TestClient:
    return TestClient(create_app(engine, artifact_root, api_token=TOKEN))


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_hosts_need_no_token(host: str) -> None:
    check_startup(host, None)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::", "example.com"])
def test_other_hosts_are_refused_without_a_token(host: str) -> None:
    assert not is_loopback(host)
    with pytest.raises(RuntimeError, match="BLACKBOX_API_TOKEN"):
        check_startup(host, None)
    check_startup(host, TOKEN)


def test_app_from_env_refuses_to_start_exposed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLACKBOX_BIND_HOST", "0.0.0.0")
    monkeypatch.delenv("BLACKBOX_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        app_from_env()


def test_token_is_required_on_v1_except_health(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}):
        response = client.get("/v1/reports", headers=headers)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"
        assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert client.post("/v1/runs", json={"case_id": "case_0007"}).status_code == 401
    assert client.get("/v1/health").status_code == 200
    ok = client.get("/v1/reports", headers={"Authorization": f"Bearer {TOKEN}"})
    assert ok.status_code == 200
    assert TOKEN not in caplog.text


def test_a_remote_peer_is_refused_when_no_token_is_set(engine: Engine, artifact_root: Path) -> None:
    app = create_app(engine, artifact_root)
    remote = TestClient(app, client=("192.168.1.10", 5000))
    assert remote.get("/v1/reports").json()["error"]["code"] == "REMOTE_NOT_ALLOWED"
    assert remote.get("/v1/health").status_code == 200
    assert TestClient(app, client=("127.0.0.1", 5000)).get("/v1/reports").status_code == 200
