# Phase 10 report — API server

## What was built

- `server.py` — FastAPI app, thin transport over the existing
  `Agent.handle()` pipeline (no forked logic):
  - `POST /ask {text}` → HUD card JSON
    `{title, body, detail, route, source, latency_ms, should_exit}`
  - `WS /stream` → `{"type": "thinking"}` then
    `{"type": "card", ...}`; `handle()` runs via
    `asyncio.to_thread` so `/health` stays responsive during
    slow LLM/search calls
  - `GET /health` → `{ok, agent, phase, auth, warning}`
  - `GET /` → phone page
  - Card fields are parsed from the one rendered HUD card
    (`parse_hud_card`), so phone/terminal/lens all show the
    same answer — no second pipeline to drift.
  - One shared `Agent` behind a lock: one Salvino, one
    memory/conversation across clients; requests serialize.
- `static/index.html` — phone PWA-style page: dark HUD-card
  UI, amber accent, renders title/body/detail/source/route/
  latency like the lens card; token prompted on 401 and kept
  in localStorage; mic button disabled-honest (Phase 11).
- Auth: `SALVINO_TOKEN` env. Set → `X-Salvino-Token` header
  (`/ask`) or `?token=` (`/stream`) enforced, 401 / WS 4401.
  Unset → auth disabled, `/health` warns. Documented in
  README + server docstring.
- `agent.py --server http://localhost:8000` — thin terminal
  client (stdlib urllib); existing CLI unchanged.
- `requirements.txt` (fastapi, uvicorn, websockets);
  `.github/workflows/tests.yml` install line gains
  `fastapi httpx` for TestClient.
- `tests/test_phase10.py` (8 tests, hermetic): health +
  no-token warning, date-question card shape + route, empty
  text 422, auth 401/200, WS thinking→card, WS auth reject,
  PWA served with disabled mic, card-parse roundtrip.
  `SALVINO_TOKEN` added to conftest env clearing.

## Honest limits

- LAN only; no cloud, no HTTPS (iPhone camera/mic will need
  HTTPS later — typing works over plain HTTP on LAN).
- Shared token = basic auth, not OAuth/per-client tokens.
- Streaming is status + final card, not token-by-token.
- Single shared conversation; concurrent clients serialize.
- No live phone test yet — first proof is David's iPhone on
  his WiFi (firewall may need an allow rule for port 8000).
