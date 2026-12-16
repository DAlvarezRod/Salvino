"""Phase 10 — API server tests (hermetic: TestClient, no keys,
no network; the date route is deterministic offline)."""

import pytest
from fastapi.testclient import TestClient

import server
from agent import Agent


@pytest.fixture()
def client():
    server.set_agent(Agent())
    with TestClient(server.app) as c:
        yield c
    server.set_agent(None)


def test_health_no_token_warns(client):
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["agent"] == "Salvino"
    assert body["auth"] == "disabled"
    assert "SALVINO_TOKEN" in body["warning"]


def test_ask_date_card_shape(client):
    res = client.post("/ask", json={"text": "que dia es mañana?"})
    assert res.status_code == 200
    card = res.json()
    for field in ("title", "body", "detail", "route",
                  "source", "latency_ms"):
        assert field in card
    assert card["route"] == "date"
    assert "mañana" in card["body"].lower() or \
        "mañana" in card["detail"].lower()
    assert isinstance(card["latency_ms"], int)


def test_ask_empty_text_422(client):
    assert client.post("/ask", json={"text": "  "}).status_code == 422


def test_auth_enforced_when_token_set(client, monkeypatch):
    monkeypatch.setenv("SALVINO_TOKEN", "test-token")
    assert client.get("/health").json()["auth"] == "token"
    assert client.post(
        "/ask", json={"text": "que dia es mañana?"}).status_code == 401
    assert client.post(
        "/ask", json={"text": "que dia es mañana?"},
        headers={"X-Salvino-Token": "wrong"}).status_code == 401
    res = client.post(
        "/ask", json={"text": "que dia es mañana?"},
        headers={"X-Salvino-Token": "test-token"})
    assert res.status_code == 200
    assert res.json()["route"] == "date"


def test_stream_thinking_then_card(client):
    with client.websocket_connect("/stream") as ws:
        ws.send_json({"text": "que dia es mañana?"})
        first = ws.receive_json()
        assert first == {"type": "thinking"}
        card = ws.receive_json()
        assert card["type"] == "card"
        assert card["route"] == "date"
        assert card["body"]


def test_stream_auth_rejected(client, monkeypatch):
    monkeypatch.setenv("SALVINO_TOKEN", "test-token")
    with pytest.raises(Exception):
        with client.websocket_connect("/stream") as ws:
            ws.receive_json()


def test_pwa_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Salvino" in res.text
    assert "localStorage" in res.text
    # Mic button present but honestly disabled (Phase 11).
    assert "disabled" in res.text


def test_parse_hud_card_roundtrip():
    from hud import render_response_with_detail
    text = render_response_with_detail(
        "Salvino", "Search", "BTC ~$44,700",
        "Detail here.\nSource: https://example.com/btc")
    card = server.parse_hud_card(text)
    assert card["title"] == "Search"
    assert "BTC" in card["body"]
    assert card["source"] == "https://example.com/btc"
