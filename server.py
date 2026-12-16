"""Phase 10 — Salvino API server: the brain leaves the terminal.

Run (on David's Victus)::

    pip install -r requirements.txt
    uvicorn server:app --host 0.0.0.0 --port 8000

Then open http://<PC-IP>:8000 on the iPhone (same WiFi) — the
phone page renders the same HUD cards the lens will show.

Architecture: this module is a THIN transport layer. It owns no
reasoning logic — every request goes through the exact same
``Agent.handle()`` pipeline as the terminal (routing, tiers,
tools, memory, honesty rules). The server only converts the
rendered HUD card into structured JSON::

    {"title", "body", "detail", "route", "source",
     "latency_ms", "should_exit"}

That JSON is the HUD Engine contract: terminal today, phone
page now, lens later — the brain never knows which.

Endpoints:
- ``GET  /``       phone PWA page (static/index.html)
- ``GET  /health`` status + auth warning when no token is set
- ``POST /ask``    {"text": "..."} -> HUD card JSON
- ``WS   /stream`` send {"text": "..."}, receive a "thinking"
                   status, then the final card JSON

Auth: set ``SALVINO_TOKEN`` (``setx`` on Windows, never paste
it in chat). When set, /ask needs header ``X-Salvino-Token``
and /stream needs ``?token=...``; wrong/missing -> 401 (WS
close 4401). When unset, auth is DISABLED and /health says so
loudly — fine on localhost, not fine exposed on a network.
The phone page asks for the token once and keeps it in
localStorage.

Honest limits: LAN only (no cloud yet), a shared token is
basic auth not OAuth, streaming is status+final-card (not
token-by-token), and one shared Agent means one conversation
— phone and terminal clients share memory/context, which is
the point (one Salvino), but concurrent requests serialize.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from agent import Agent
from config import AGENT_NAME
from dispatcher import parse_command, strip_wake_word
from routing import route_question

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Salvino", version="phase-10")

# One Salvino: a single Agent (brain + memory + conversation)
# shared by every client. Requests serialize on the lock so
# two clients can't interleave inside one handle() call.
_agent: Agent | None = None
_lock = threading.Lock()


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent


def set_agent(agent: Agent | None) -> None:
    """Inject an Agent (tests). None resets to lazy default."""
    global _agent
    _agent = agent


def _expected_token() -> str:
    return os.environ.get("SALVINO_TOKEN", "").strip()


def _check_token(provided: str | None) -> None:
    expected = _expected_token()
    if expected and (provided or "") != expected:
        raise HTTPException(status_code=401,
                            detail="Missing or wrong X-Salvino-Token")


# -- HUD card parsing -------------------------------------------------------
# Agent.handle() returns the rendered terminal card (+ DETAIL).
# The server parses that ONE rendering back into fields rather
# than forking a second answer pipeline — what the phone shows
# is byte-for-byte what the terminal shows.

def parse_hud_card(hud_text: str) -> dict:
    """Rendered card text -> {title, body, detail, source}."""
    if hud_text == "__CLEAR__":
        return {"title": "Clear", "body": "", "detail": "",
                "source": ""}
    card_part, _, detail_part = hud_text.partition("\nDETAIL:")
    title, body_lines = "Salvino", []
    for line in card_part.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        inner = line[1:-1].strip()
        if "|" in inner and not body_lines and title == "Salvino":
            # Header: "◉ Salvino | TITLE"
            title = inner.split("|", 1)[1].strip().title() or title
        elif inner:
            body_lines.append(inner)
    detail = detail_part.strip()
    source = ""
    match = re.search(r"^Source:\s*(\S+)\s*$", detail, re.MULTILINE)
    if match:
        source = match.group(1)
    return {"title": title, "body": " ".join(body_lines),
            "detail": detail, "source": source}


def _route_of(text: str) -> str:
    """Route label for the card: command, or the brain route."""
    parsed = parse_command(text)
    if parsed.name not in ("unknown", "empty"):
        return "command"
    plain = strip_wake_word(text).strip()
    if not plain:
        return "command"
    try:
        return route_question(plain)["route"]
    except Exception:
        return "daily"


def ask_agent(text: str) -> dict:
    """Run one input through the real pipeline -> card JSON."""
    started = time.perf_counter()
    with _lock:
        hud_text, should_exit = get_agent().handle(text)
    card = parse_hud_card(hud_text)
    card["route"] = _route_of(text)
    card["latency_ms"] = round((time.perf_counter() - started) * 1000)
    card["should_exit"] = bool(should_exit)
    return card


# -- HTTP / WS endpoints ----------------------------------------------------

class AskRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> dict:
    token_set = bool(_expected_token())
    return {
        "ok": True,
        "agent": AGENT_NAME,
        "phase": 10,
        "auth": "token" if token_set else "disabled",
        "warning": ("" if token_set else
                    "SALVINO_TOKEN is not set — anyone on this "
                    "network can talk to Salvino. Set it before "
                    "exposing the server beyond localhost."),
    }


@app.post("/ask")
def ask(req: AskRequest,
        x_salvino_token: str | None = Header(default=None)) -> dict:
    _check_token(x_salvino_token)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=422,
                            detail="text must not be empty")
    return ask_agent(text)


@app.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    expected = _expected_token()
    if expected and websocket.query_params.get("token", "") != expected:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive_json()
            text = str(message.get("text", "")).strip()
            if not text:
                await websocket.send_json(
                    {"type": "error", "detail": "text must not be empty"})
                continue
            await websocket.send_json({"type": "thinking"})
            # handle() can block on LLM/search for seconds; run
            # it off the event loop so /health stays responsive.
            import asyncio
            card = await asyncio.to_thread(ask_agent, text)
            await websocket.send_json({"type": "card", **card})
    except Exception:
        # Client disconnected or sent garbage — the session
        # ends; Salvino himself keeps running.
        return


@app.get("/")
def index():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return JSONResponse({"error": "static/index.html missing"},
                            status_code=500)
    return FileResponse(page, media_type="text/html")
